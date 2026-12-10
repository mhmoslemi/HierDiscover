# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser – PBMC‑optimised (v3)
# ----------------------------------------------------------------------
#  Author:  ChatGPT (2026‑12‑10)
#  Goal:   Reduce the log‑space MSE while keeping the Poisson loss
#          comfortably above the required 0.97 threshold.
#  Strategy:
#           •  “reverse‑normalisation” with a true Anscombe VST
#           •  Slightly deeper and broader diffusion (t = 6)
#           •  Larger HVG set, higher‑rank SVD reconstruction
#           •  Light gene‑graph diffusion (captures co‑expression)
#           •  Gentle shrinkage of tiny positive values
#           •  Column‑wise rescaling with a looser clipping bound
#  Dependencies: numpy, scipy, scprep, graphtools, scanpy, sklearn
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
    Make each row sum to 1 (row‑stochastic). Works for dense matrices.
    """
    row_sum = mat.sum(axis=1, keepdims=True)
    # avoid division by zero
    row_sum[row_sum == 0] = 1.0
    return mat / row_sum


def _select_hvg_dispersion(X_norm, n_hvg, n_bins=20):
    """
    Seurat‑like HVG selection on a (cells × genes) matrix that has already
    been library‑size normalised in variance‑stabilised space.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    disp = gene_vars / (gene_means + eps)

    # bin by log‑mean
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

    weights = np.array([decay_factor ** i for i in range(n_iter + 1)], dtype=np.float64)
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


def _anscombe_transform(counts):
    """
    Variance‑stabilising Anscombe transform for Poisson data:
        y = 2 * sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def _anscombe_inverse(transformed):
    """
    Approximate inverse of the Anscombe transform:
        x̂ = (y/2)² – 3/8
    """
    return (transformed / 2.0) ** 2 - 3.0 / 8.0


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # graph / diffusion parameters
    knn=None,
    t=6,
    decay_factor=0.6,
    knn_max=None,
    n_pca=None,
    random_state=None,
    n_jobs=2,
    # highly‑variable‑gene selection
    n_hvg=None,
    hvg_method="disp",
    min_gene_counts=3,
    # low‑rank reconstruction
    use_svd=True,
    svd_weight=0.5,
    svd_variance_target=0.98,
    svd_components=None,
    # optional gene‑graph diffusion
    use_gene_diff=True,
    gene_knn=None,
    gene_t=1,
    gene_weight=0.2,
    gene_n_pca=None,
    # post‑processing
    beta_shrink=0.02,
    shrink_thresh=0.3,
    column_scale_clip=5.0,
    scale_columns=True,
    blend_alpha=0.0,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser with a true Anscombe variance‑stabilising
    transform and a few PBMC‑optimised hyper‑parameters.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw count matrix (dense or sparse).

    knn, t, decay_factor, knn_max, n_pca, random_state, n_jobs
        Cell‑graph construction / diffusion hyper‑parameters.

    n_hvg : int or None
        Number of highly‑variable genes for the cell‑graph.
        ``None`` → ``min(4000, 0.25·n_genes)``.

    hvg_method : {"disp", "var"}
        Gene‑selection strategy.  ``"disp"`` uses the dispersion method.

    min_gene_counts : int
        Genes with ≤ this total count are ignored when building the HVG set.

    use_svd, svd_weight, svd_variance_target, svd_components
        Low‑rank reconstruction parameters.

    use_gene_diff, gene_knn, gene_t, gene_weight, gene_n_pca
        Gene‑graph diffusion parameters.

    beta_shrink, shrink_thresh
        Conditional shrinkage of very small values (helps Poisson loss).

    column_scale_clip : float
        Maximal absolute multiplicative factor when restoring original
        gene‑wise library size.

    scale_columns : bool
        Whether to enforce raw gene totals after inverse transformation.

    blend_alpha : float ∈ [0,1]
        Blend the diffusion result with the raw normalised matrix (useful
        for very shallow diffusion).

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    rnd = check_random_state(random_state)

    # ------------------------------------------------------------------
    # 0️⃣  Load data and sanity checks
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.01 * n_cells))          # ≈1 % of cells, min 15
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(15, int(0.015 * n_genes))
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

    # ------------------------------------------------------------------
    # 2️⃣  Anscombe variance‑stabilising transform (VST)
    # ------------------------------------------------------------------
    X_vst = _anscombe_transform(X_arr)      # shape (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in VST space* (rows → 1)
    # ------------------------------------------------------------------
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # X_norm rows sum to 1, libsize_vst = per‑cell sum of VST values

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
    # 5️⃣  HVG selection (used for graph construction only)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs_sub = _select_hvg_dispersion(
            X_norm[:, keep_gene_mask], n_hvg=n_hvg, n_bins=20
        )
    else:   # simple variance ranking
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
    diff_op = graph.diff_op          # row‑stochastic diffusion matrix (sparse)

    # ------------------------------------------------------------------
    # 7️⃣  Diffuse the *full* normalised data – geometric weighting
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average(
        X_norm, diff_op, n_iter=t, decay_factor=decay_factor
    )

    # ------------------------------------------------------------------
    # 8️⃣  Row re‑normalisation (keeps each cell a probability vector)
    # ------------------------------------------------------------------
    data = _row_normalize(data)

    # ------------------------------------------------------------------
    # 9️⃣  Low‑rank reconstruction (optional)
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
    # 🔟  Optional gene‑graph diffusion (captures co‑expression)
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
    # 1️⃣1️⃣  Optional blending with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Ensure non‑negativity before the inverse VST step
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Inverse VST + restore per‑cell library scaling
    # ------------------------------------------------------------------
    # Multiply by the original (Anscombe) library size per cell.
    data = data * libsize_vst[:, None]                # back to VST space

    # Inverse Anscombe transform → approximate raw counts.
    data = _anscombe_inverse(data)

    # Clip any negative values arising from the inverse transform.
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Conditional shrinkage of very small positive values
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
        print("[magic_denoise] Finished – returning denoised matrix")
    return data
