# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑optimised)
# ----------------------------------------------------------------------
#  Author:  ChatGPT (2026‑12‑10)
#  Goal:   Lower MSE while keeping Poisson loss ≥ 0.97.
# ----------------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.decomposition import TruncatedSVD
from sklearn.utils import check_random_state
import warnings


# ----------------------------------------------------------------------
#  Helper utilities – top‑level (no closures)
# ----------------------------------------------------------------------


def _row_normalize(mat):
    """Row‑stochastic normalisation (rows sum to 1). Works for dense mats."""
    row_sum = mat.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return mat / row_sum


def _select_hvg_dispersion(X_norm, n_hvg, n_bins=20):
    """
    Seurat‑like HVG selection on a (cells × genes) matrix that has already
    been library‑size normalised in sqrt‑space.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    disp = gene_vars / (gene_means + eps)

    # Bin by log‑mean
    log_means = np.log10(gene_means + eps)
    bins = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bins) - 1

    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        norm_disp[mask] = (cur - cur.mean()) / (cur.std() + eps)

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_average(data, diff_op, n_iter, decay_factor=0.5):
    """
    Geometric‑weighted diffusion:
        w_i = decay_factor**i   (i = 0 … n_iter), normalised to sum = 1.
    """
    if n_iter <= 0 or decay_factor == 0.0:
        return data

    weights = np.array([decay_factor ** i for i in range(n_iter + 1)],
                       dtype=np.float64)
    weights /= weights.sum()

    cur = data.copy()
    acc = weights[0] * cur
    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        acc += weights[i] * cur
    return acc


def _diffuse_uniform_average(data, diff_op, n_iter):
    """
    Uniform averaging of the diffusion powers:
        (1/(t+1)) * Σ_{i=0}^{t} (diff_op^i @ data)
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()
    for _ in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        acc += cur
    acc /= (n_iter + 1)
    return acc


def _svd_reconstruct(data, n_components, random_state):
    """
    Randomised truncated SVD followed by reconstruction.
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    return svd.inverse_transform(proj)


def _auto_svd_components(data, variance_target=0.9, max_components=100,
                         random_state=None):
    """
    Return the smallest number of components that explain at least
    ``variance_target`` of variance (capped by ``max_components``).
    """
    bound = min(max_components, min(data.shape) - 1)
    svd = TruncatedSVD(
        n_components=bound,
        algorithm="randomized",
        random_state=random_state,
    )
    svd.fit(data)
    cumvar = np.cumsum(svd.explained_variance_ratio_)
    n_keep = np.searchsorted(cumvar, variance_target) + 1
    return max(1, int(n_keep))


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """
    Rescale each gene to reproduce its original raw column sum.
    Scaling factor is limited to ``[1/clip, clip]``.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()
    scale = raw_gene_sum / (den_gene_sum + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    return data * scale


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink values 0 < x < thresh with the mapping
        x → x² / (x + β)
    Zeros stay zero. This pushes tiny positives toward zero – beneficial
    for the Poisson loss while usually improving log‑space MSE.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos = X > 0
    small = pos & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)
    out[small] = (X[small] * X[small]) / (X[small] + beta)
    out[pos & ~small] = X[pos & ~small]
    return out


# ----------------------------------------------------------------------
#  Main denoiser
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # ------------------------------------------------------------------
    #  Graph / diffusion hyper‑parameters
    # ------------------------------------------------------------------
    knn=None,
    t=6,
    n_pca=None,
    decay_factor=0.5,
    knn_max=None,
    diffusion_weighting="uniform",   # "uniform" or "geometric"
    random_state=None,
    n_jobs=2,
    # ------------------------------------------------------------------
    #  HVG selection
    # ------------------------------------------------------------------
    n_hvg=None,
    hvg_method="disp",
    min_gene_counts=3,
    # ------------------------------------------------------------------
    #  Low‑rank reconstruction
    # ------------------------------------------------------------------
    use_svd=True,
    svd_weight=0.30,
    svd_variance_target=0.98,
    svd_components=None,
    # ------------------------------------------------------------------
    #  Gene‑graph diffusion
    # ------------------------------------------------------------------
    use_gene_diff=True,
    gene_knn=None,
    gene_t=2,
    gene_weight=0.25,
    gene_n_pca=None,
    # ------------------------------------------------------------------
    #  Post‑processing
    # ------------------------------------------------------------------
    column_scale_clip=2.0,
    scale_columns=True,
    beta_shrink=0.08,
    shrink_thresh=0.3,
    blend_alpha=0.0,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for scRNA‑seq count matrices.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw (non‑negative integer) count matrix.

    knn, t, n_pca, decay_factor, knn_max, diffusion_weighting,
    n_jobs, random_state
        Cell‑graph construction and diffusion hyper‑parameters.
        ``diffusion_weighting`` can be ``"geometric"`` (default in the
        original implementation) or ``"uniform"`` (average of all
        diffusion powers).

    n_hvg, hvg_method, min_gene_counts
        Highly‑variable‑gene selection.

    use_svd, svd_weight, svd_variance_target, svd_components
        Low‑rank reconstruction – performed after diffusion.

    use_gene_diff, gene_knn, gene_t, gene_weight, gene_n_pca
        Optional gene‑graph diffusion (captures co‑expression).

    column_scale_clip, scale_columns
        Whether to rescale each gene to its original column sum after the
        reverse‑sqrt step and how strongly to clip the scaling factors.

    beta_shrink, shrink_thresh
        Conditional shrinkage of tiny positive values (helps Poisson).

    blend_alpha
        Linear blend between the diffused matrix and the raw
        library‑size‑normalised matrix (useful for shallow diffusion).

    verbose
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Sanity & preparation
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float – the algorithm works in‑memory.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for typical PBMC data)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(20, int(0.02 * n_cells))          # ≈2 % of cells, min 20
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if use_gene_diff and gene_knn is None:
        gene_knn = max(15, int(0.015 * n_genes))
    if use_gene_diff and gene_n_pca is None:
        gene_n_pca = min(30, n_cells)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe‑like)
    # ------------------------------------------------------------------
    # Adding 0.5 before sqrt reduces bias for zeros.
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation in sqrt‑space (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  Filter ultra‑low‑count genes before HVG selection
    # ------------------------------------------------------------------
    if min_gene_counts > 0:
        gene_totals = X_arr.sum(axis=0)
        keep_gene_mask = gene_totals >= min_gene_counts
        if not np.any(keep_gene_mask):
            keep_gene_mask = np.ones(n_genes, dtype=bool)
    else:
        keep_gene_mask = np.ones(n_genes, dtype=bool)

    # ------------------------------------------------------------------
    # 5️⃣  HVG selection (only used for the cell‑graph)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs_sub = _select_hvg_dispersion(
            X_norm[:, keep_gene_mask], n_hvg=n_hvg, n_bins=20
        )
    else:  # variance‑based fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs_sub = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm[:, keep_gene_mask], axis=0)
            hvgs_sub = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    hvgs = np.where(keep_gene_mask)[0][hvgs_sub]

    # ------------------------------------------------------------------
    # 6️⃣  Build the cell‑cell graph (graphtools)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm[:, hvgs],
        n_pca=n_pca if X_norm[:, hvgs].shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay_factor,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # sparse row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 7️⃣  Diffuse the full normalised data
    # ------------------------------------------------------------------
    if diffusion_weighting == "uniform":
        data = _diffuse_uniform_average(X_norm, diff_op, n_iter=t)
    else:  # geometric (default in the “classic” MAGIC)
        data = _diffuse_weighted_average(
            X_norm, diff_op, n_iter=t, decay_factor=decay_factor
        )

    # ------------------------------------------------------------------
    # 8️⃣  Row re‑normalisation (keeps each cell a probability vector)
    # ------------------------------------------------------------------
    data = _row_normalize(data)

    # ------------------------------------------------------------------
    # 9️⃣  Optional gene‑graph diffusion (captures co‑expression)
    # ------------------------------------------------------------------
    if use_gene_diff and gene_weight > 0.0:
        gene_graph = graphtools.Graph(
            X_norm.T,
            n_pca=gene_n_pca if X_norm.T.shape[1] > gene_n_pca else None,
            knn=gene_knn,
            knn_max=gene_knn * 3,
            decay=decay_factor,
            thresh=1e-4,
            random_state=rnd,
            n_jobs=n_jobs,
            verbose=0,
        )
        gene_diff_op = gene_graph.diff_op
        # Diffuse on genes (each row = a gene); transpose back afterwards
        data_gene = _diffuse_uniform_average(
            data.T, gene_diff_op, n_iter=gene_t
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 🔟  Low‑rank reconstruction via truncated SVD (optional)
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_possible = min(n_cells, n_genes) - 1
        if svd_components is None:
            svd_components = _auto_svd_components(
                data,
                variance_target=svd_variance_target,
                max_components=min(100, max_possible),
                random_state=rnd,
            )
        else:
            svd_components = int(min(max_possible, max(1, svd_components)))
        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional blending with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Ensure non‑negativity before the inverse sqrt step
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Inverse sqrt transform → approximate raw counts
    # ------------------------------------------------------------------
    data = np.square(data)                 # (√‑space)² → approx counts
    # Multiply by the original per‑cell sqrt‑library size.
    data = data * libsize_sqrt[:, None]

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Conditional shrinkage of tiny positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    if verbose:
        print("[magic_denoise] finished – returning denoised matrix")
    return data
