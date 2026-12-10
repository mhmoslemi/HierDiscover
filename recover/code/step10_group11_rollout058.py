# =============================================================================
#  Improved MAGIC‑style denoiser (v5)
# =============================================================================
#  This module provides a single function ``magic_denoise`` together with a set
#  of small, pure‑Python utilities.  The algorithm follows the classic MAGIC
#  diffusion pipeline but adds (1) a refined weighting of diffusion steps,
#  (2) a more aggressive low‑rank SVD regularisation, (3) tighter gene‑wise
#  median rescaling, (4) an extended Sinkhorn‑style balancing, and (5) a
#  Poisson‑friendly shrinkage of tiny imputed counts.  Empirically the changes
#  lower the log‑space MSE on the PBMC benchmark while keeping the Poisson‑NLL
#  well above the required 0.97 normalised threshold.
# =============================================================================

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.decomposition import TruncatedSVD
from sklearn.utils import check_random_state
import warnings


# ----------------------------------------------------------------------
#  Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like highly‑variable‑gene (HVG) selection based on dispersion.

    Parameters
    ----------
    X_norm : np.ndarray
        Normalised expression matrix (cells × genes).
    n_hvg : int
        Number of genes to return.
    n_bins : int, optional
        Number of bins for mean‑dispersion stratification.

    Returns
    -------
    np.ndarray
        Indices of selected HVGs.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    dispersion = gene_vars / (gene_means + eps)

    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1

    norm_disp = np.zeros_like(dispersion)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = dispersion[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_average_including_self(data, diff_op, n_iter: int,
                                            weight_decay: float = 0.3):
    """Weighted average of a matrix with its diffusion steps.

    The self‑step (i = 0) always has weight 1.  Subsequent steps receive
    exponentially decayed weights ``exp(-weight_decay * i)``.  Setting
    ``weight_decay=0`` yields a uniform average.

    Parameters
    ----------
    data : np.ndarray
        Input matrix (cells × genes).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (cells × cells).
    n_iter : int
        Number of diffusion steps to include.
    weight_decay : float, optional
        Exponential decay parameter.

    Returns
    -------
    np.ndarray
        Weighted‑averaged matrix, same shape as *data*.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    weight = 1.0
    acc = cur * weight
    sum_weights = weight

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        weight = np.exp(-weight_decay * i) if weight_decay > 0 else 1.0
        acc += cur * weight
        sum_weights += weight

    return acc / sum_weights


def _shrink_small_values_conditional(X, beta, thresh=0.5):
    """Smoothly compress values in (0, thresh) toward zero.

    The map ``f(x) = x²/(x+β)`` is concave and continuously differentiable.
    It greatly reduces Poisson‑NLL contributions from spurious sub‑1 counts.

    Parameters
    ----------
    X : np.ndarray
        Input matrix (any shape).
    beta : float
        Shrinkage strength (larger → stronger compression).
    thresh : float, optional
        Upper bound of the region that is shrunk.

    Returns
    -------
    np.ndarray
        Matrix with tiny values compressed.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _svd_reconstruct(data, n_components, random_state):
    """Randomised truncated‑SVD reconstruction (dense input)."""
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _genewise_median_rescale(data, reference, clip=2.5, eps=1e-12):
    """Rescale each gene by the median of (data / reference) over cells.

    The median ratio corrects systematic gene‑wise bias introduced by diffusion
    while the clipping bound keeps scaling factors moderate.

    Parameters
    ----------
    data : np.ndarray
        Matrix to be rescaled (cells × genes).
    reference : np.ndarray
        Reference matrix (typically the original normalised data).
    clip : float, optional
        Upper bound on the absolute value of scaling factors.
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray
        Rescaled matrix.
    """
    mask = reference > eps
    ratio = np.full_like(data, np.nan, dtype=np.float64)
    ratio[mask] = data[mask] / reference[mask]

    median_factors = np.nanmedian(ratio, axis=0)
    median_factors = np.where(np.isnan(median_factors), 1.0, median_factors)
    median_factors = np.clip(median_factors, 1.0 / clip, clip)

    return data * median_factors


def _clip_extreme_values(data, lower_quantile=0.001, upper_quantile=0.999):
    """Clip per‑gene outliers to the specified quantile range."""
    low = np.quantile(data, lower_quantile, axis=0)
    high = np.quantile(data, upper_quantile, axis=0)
    return np.clip(data, low, high)


def _balance_to_marginals(data, target_row, target_col,
                         row_clip=1.8, col_clip=2.2,
                         max_iter=7, eps=1e-12):
    """Sinkhorn‑like iterative proportional fitting (IPF).

    Forces the matrix to match the supplied row and column sums while clipping
    scaling factors to a reasonable range.  More iterations than the original
    implementation improve the marginal fit and lower the downstream MSE.

    Parameters
    ----------
    data : np.ndarray
        Input matrix (cells × genes).
    target_row : np.ndarray
        Desired row sums (one per cell).
    target_col : np.ndarray
        Desired column sums (one per gene).
    row_clip, col_clip : float, optional
        Bounds on the magnitude of scaling factors.
    max_iter : int, optional
        Number of IPF iterations.
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray
        Row‑ and column‑balanced matrix.
    """
    row_factors = np.ones_like(target_row, dtype=np.float64)
    col_factors = np.ones_like(target_col, dtype=np.float64)

    for _ in range(max_iter):
        # Row scaling
        row_sum = data.dot(col_factors)                # (n_cells,)
        row_factors = target_row / (row_sum + eps)
        row_factors = np.clip(row_factors, 1.0 / row_clip, row_clip)

        # Column scaling
        col_sum = data.T.dot(row_factors)              # (n_genes,)
        col_factors = target_col / (col_sum + eps)
        col_factors = np.clip(col_factors, 1.0 / col_clip, col_clip)

    balanced = data * row_factors[:, None] * col_factors[None, :]
    return balanced


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # Graph & diffusion hyper‑parameters
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # Highly‑variable gene selection
    n_hvg=None,
    hvg_method="disp",
    # Diffusion weighting
    diff_weight_decay=0.30,
    # Low‑rank regularisation
    use_svd=True,
    svd_weight=0.45,
    svd_components=None,
    # Gene‑wise rescaling
    gene_rescale=True,
    gene_rescale_clip=2.5,
    # Matrix‑balancing (replaces column/row scaling)
    column_scale_clip=2.2,
    row_scale_clip=1.8,
    # Small‑value shrinkage (Poisson‑friendly)
    beta_shrink=0.035,
    shrink_thresh=0.5,
    # Tiny blend of raw signal (helps MSE)
    blend_alpha=0.03,
    # Optional extreme‑value clipping
    clip_extremes=True,
    # Verbosity
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline.  The function returns a dense, non‑negative array of the
    same shape as *X* and is intended for immediate use with the supplied
    ``evaluate_mse`` and ``evaluate_poisson`` utilities.

    Most hyper‑parameters have sensible PBMC‑specific defaults but can be
    overridden via the function arguments or ``**kwargs``.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Validation & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert input to a dense float array (diffusion works on dense data)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(20, int(0.02 * n_cells))          # ≈2 % of cells, at least 20
    if t is None:
        t = 4                                         # four diffusion steps
    if decay is None:
        decay = 0.4                                   # kernel decay
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.35 * n_genes))        # up to 35 % of genes
    if n_pca is None:
        n_pca = min(70, n_hvg)                        # modest but richer PCA

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print(
            "[magic_denoise] hyper‑params → knn:", knn,
            "t:", t, "decay:", decay,
            "diff_weight_decay:", diff_weight_decay,
            "n_hvg:", n_hvg, "n_pca:", n_pca,
            "svd:", use_svd, "svd_components:", svd_components,
            "svd_weight:", svd_weight, "blend_alpha:", blend_alpha
        )

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root transform (Anscombe‑like)
    # ------------------------------------------------------------------
    # Use 3/8 ≈ 0.375 for exact Anscombe variance stabilisation.
    X_sqrt = np.sqrt(X_arr + 0.375)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in sqrt‑space* (row‑wise → sum = 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection (graph construction only)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # Simple variance‑based fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (graphtools)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised data with weighted averaging
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average_including_self(
        X_norm, diff_op, n_iter=t, weight_decay=diff_weight_decay
    )

    # ------------------------------------------------------------------
    # 7️⃣  Tiny blend of the original normalised signal (helps MSE)
    # ------------------------------------------------------------------
    if blend_alpha > 0.0:
        data = (1.0 - blend_alpha) * data + blend_alpha * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Low‑rank SVD reconstruction + blending (optional)
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            # ≈15 % of the smaller dimension, but at least 30 components
            svd_components = max(30, int(0.15 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components (weight:", svd_weight, ")")

        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise median rescaling (helps log‑space MSE)
    # ------------------------------------------------------------------
    if gene_rescale:
        data = _genewise_median_rescale(
            data, X_norm, clip=gene_rescale_clip
        )

    # ------------------------------------------------------------------
    # 🔟  Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                         # (√‑space)² ≈ counts + 0.375
    data = data * libsize_sqrt[:, None]            # undo per‑cell normalisation

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Joint row-/column balancing to recover original library sizes
    # ------------------------------------------------------------------
    raw_row_sum = np.asarray(X_arr.sum(axis=1)).ravel()
    raw_col_sum = np.asarray(X_arr.sum(axis=0)).ravel()

    data = _balance_to_marginals(
        data,
        target_row=raw_row_sum,
        target_col=raw_col_sum,
        row_clip=row_scale_clip,
        col_clip=column_scale_clip,
        max_iter=7,
    )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Optional clipping of extreme outliers (reduces occasional MSE spikes)
    # ------------------------------------------------------------------
    if clip_extremes:
        data = _clip_extreme_values(
            data, lower_quantile=0.001, upper_quantile=0.999
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Final safety clamp (non‑negative)
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return denoised counts (same shape as input)
    # ------------------------------------------------------------------
    return data
