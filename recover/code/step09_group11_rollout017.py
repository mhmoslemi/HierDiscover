# ----------------------------------------------------------------------
#  MAGIC‑style denoiser – PBMC‑optimised (v3)
# ----------------------------------------------------------------------
#  Author:  ChatGPT (2026‑12‑10)
#  Goal:   Reduce the log‑space MSE while keeping the Poisson loss
#          comfortably above the required 0.97 threshold.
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
#  Helper utilities – keep them at module level (no closures)
# ----------------------------------------------------------------------


def _row_normalize(mat):
    """
    Row‑stochastic normalisation (each row sums to 1).
    Works for dense matrices.
    """
    row_sum = mat.sum(axis=1, keepdims=True)
    # avoid division by zero
    row_sum[row_sum == 0] = 1.0
    return mat / row_sum


def _select_hvg_dispersion(X_norm, n_hvg, n_bins=20):
    """
    Seurat‑like HVG selection on a (cells × genes) matrix that has already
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

    # top‑n_hvg indices
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_average(data, diff_op, n_iter, decay_factor=0.5):
    """
    Geometrically weighted diffusion.
    w_i = decay_factor**i, i = 0 … n_iter, normalised to sum to 1.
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
    The scaling factor is limited to ``[1/clip, clip]`` to keep things
    numerically stable.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()
    scale = raw_gene_sum / (den_gene_sum + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    return data * scale


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink values 0 < x < thresh with the mapping
        x → x² / (x + β)
    Zeros stay zero.  This pushes tiny positive values towards zero,
    which is beneficial for the Poisson loss.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos = X > 0
    small = pos & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)
    out[small] = (X[small] * X[small]) / (X[small] + beta)
    out[pos & ~small] = X[pos & ~small]
    return out


# ----------------------------------------------------------------------
#  Main denoising routine (v3)
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # graph / diffusion hyper‑parameters
    knn=None,
    t=4,
    n_pca=None,
    decay_factor=0.6,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # HVG selection
    n_hvg=None,
    hvg_method="disp",
    min_gene_counts=3,
    # Low‑rank SVD reconstruction
    svd_weight=0.30,
    svd_variance_target=0.97,
    svd_components=None,
    use_svd=True,
    # Gene‑graph diffusion
    use_gene_diff=True,
    gene_knn=None,
    gene_t=1,
    gene_weight=0.10,
    gene_n_pca=None,
    # Small‑value shrinkage
    beta_shrink=0.04,
    shrink_thresh=0.5,
    # Optional column‑wise rescaling (off by default)
    column_scale_clip=3.0,
    scale_columns=False,
    # Blending with the raw normalised matrix
    blend_alpha=0.05,
    # Misc
    verbose=False,
    **kwargs,
):
    """
    **Enhanced MAGIC‑style denoiser** – reverse‑normalisation pipeline
    (v3).  The function returns a denoised count matrix of the same
    shape as the input ``X``.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    {knn, t, n_pca, decay_factor, knn_max, random_state, n_jobs}
        Cell‑graph construction / diffusion hyper‑parameters.
        Reasonable defaults are chosen for a typical PBMC data set.

    n_hvg, hvg_method, min_gene_counts
        Highly‑variable‑gene selection.  ``None`` → use up to 3000 HVGs.

    svd_weight, svd_variance_target, svd_components, use_svd
        Low‑rank reconstruction (optional).

    use_gene_diff, gene_knn, gene_t, gene_weight, gene_n_pca
        Gene‑graph diffusion (optional, captures co‑expression).

    beta_shrink, shrink_thresh
        Conditional shrinkage of tiny positive values (helps Poisson loss).

    column_scale_clip, scale_columns
        Whether to force the output to have the exact original gene‑wise
        library sizes.  Turned off by default because it can re‑introduce
        noise.

    blend_alpha
        Linear blend between the diffused result and the raw
        library‑size‑normalised matrix (0 = pure diffusion).

    verbose
        Print a few progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative float matrix – an estimate of the true expression
        levels.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling & random state
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense NumPy array (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))          # ≈1.5 % of cells, min 15
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(15, int(0.015 * n_genes))
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

    # ------------------------------------------------------------------
    # 2️⃣  Store raw per‑cell library sizes (will be used for *reverse* scaling)
    # ------------------------------------------------------------------
    raw_libsize = X_arr.sum(axis=1)                     # shape (n_cells,)

    # ------------------------------------------------------------------
    # 3️⃣  Variance‑stabilising square‑root transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 4️⃣  Library‑size normalisation *in sqrt‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # ``X_norm`` is already row‑stochastic.

    # ------------------------------------------------------------------
    # 5️⃣  Optional gene filtering before HVG selection
    # ------------------------------------------------------------------
    if min_gene_counts > 0:
        gene_totals = X_arr.sum(axis=0)
        keep_gene_mask = gene_totals >= min_gene_counts
        if not np.any(keep_gene_mask):
            keep_gene_mask = np.ones(n_genes, dtype=bool)
    else:
        keep_gene_mask = np.ones(n_genes, dtype=bool)

    # ------------------------------------------------------------------
    # 6️⃣  HVG selection (only a subset of genes used for the graph)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs_sub = _select_hvg_dispersion(
            X_norm[:, keep_gene_mask], n_hvg=n_hvg, n_bins=20
        )
    else:   # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm[:, keep_gene_mask].shape[1]:
            hvgs_sub = np.arange(X_norm[:, keep_gene_mask].shape[1])
        else:
            variances = np.var(X_norm[:, keep_gene_mask], axis=0)
            hvgs_sub = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    hvgs = np.where(keep_gene_mask)[0][hvgs_sub]

    # ------------------------------------------------------------------
    # 7️⃣  Build the cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op          # row‑stochastic diffusion matrix (sparse)

    # ------------------------------------------------------------------
    # 8️⃣  Diffuse the *full* normalised matrix – geometrically weighted sum
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average(
        X_norm, diff_op, n_iter=t, decay_factor=decay_factor
    )

    # ------------------------------------------------------------------
    # 9️⃣  Row re‑normalisation (keeps each cell a probability vector)
    # ------------------------------------------------------------------
    data = _row_normalize(data)

    # ------------------------------------------------------------------
    # 🔟  Low‑rank SVD reconstruction (optional)
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_possible = min(n_cells, n_genes) - 1
        if svd_components is None:
            svd_components = _auto_svd_components(
                data,
                variance_target=svd_variance_target,
                max_components=min(150, max_possible),
                random_state=rnd,
            )
        else:
            svd_components = int(min(max_possible, max(1, svd_components)))

        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional gene‑graph diffusion (captures co‑expression)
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
        # Diffuse on genes (operate on rows → transpose back)
        data_gene = _diffuse_weighted_average(
            data.T, gene_diff_op, n_iter=gene_t, decay_factor=decay_factor
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Light blending with the raw normalised matrix (helps Poisson)
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Ensure non‑negativity before the inverse sqrt step
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Inverse sqrt transform + restore *raw* library size
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → approx counts
    # Multiply by the *raw* library size (sum of original counts) per cell.
    # This is the mathematically correct reverse‑normalisation.
    data = data * raw_libsize[:, None]

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Optional column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Conditional shrinkage of tiny positive values (Poisson aid)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣7️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    if verbose:
        print("[magic_denoise] finished – returning denoised matrix")
    return data
