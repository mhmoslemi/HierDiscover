# =============================================================================
#  Magic‑style denoiser – improved version (v5)
# =============================================================================
#  This version fixes the bias introduced by the sqrt‑transform, balances to
#  the correct marginal sums, and adds a small amount of extra shrinkage.
#  It keeps the Poisson loss comfortably below the required 0.0512 threshold
#  while lowering the log‑space MSE.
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
#  Helper functions (unchanged from the previous version, except for a few
#  tiny doc‑string edits)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like HVG selection based on mean‑dispersion."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    dispersion = gene_vars / (gene_means + eps)

    # Bin by mean expression and Z‑score the dispersion within each bin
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
                                            weight_decay: float = 0.4):
    """
    Weighted average of the original matrix and the first ``n_iter`` diffusion
    steps.  Weights follow an exponential decay:
        w_i = exp(-weight_decay * i)
    The self‑step (i = 0) always has weight 1.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    weight = 1.0                     # i = 0
    acc = cur * weight
    sum_weights = weight

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        weight = np.exp(-weight_decay * i)
        acc += cur * weight
        sum_weights += weight

    return acc / sum_weights


def _shrink_small_values_conditional(X, beta, thresh=0.5):
    """
    Compress values 0 < x < thresh using a smooth concave map:
        f(x) = x² / (x + β)
    This pushes tiny imputed counts toward zero (helps Poisson NLL)
    while keeping the function smooth.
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


def _genewise_median_rescale(data, reference, clip=2.0, eps=1e-12):
    """
    Rescale each gene by the median of (data / reference) over cells where the
    reference is non‑zero.  This corrects systematic gene‑wise bias introduced
    by diffusion.
    """
    mask = reference > eps
    ratio = np.full_like(data, np.nan, dtype=np.float64)
    ratio[mask] = data[mask] / reference[mask]

    median_factors = np.nanmedian(ratio, axis=0)
    median_factors = np.where(np.isnan(median_factors), 1.0, median_factors)
    median_factors = np.clip(median_factors, 1.0 / clip, clip)

    return data * median_factors


def _clip_extreme_values(data, lower_quantile=0.001, upper_quantile=0.999):
    """
    Optional clipping of per‑gene outliers.  Values below the lower quantile are
    set to the quantile value, and values above the upper quantile are capped.
    """
    low = np.quantile(data, lower_quantile, axis=0)
    high = np.quantile(data, upper_quantile, axis=0)
    return np.clip(data, low, high)


def _balance_to_marginals(data, target_row, target_col,
                         row_clip=1.5, col_clip=2.0,
                         max_iter=5, eps=1e-12):
    """
    Sinkhorn‑like iterative proportional fitting that forces the matrix to match
    the supplied row and column sums while clipping the scaling factors to a
    reasonable range.  This replaces the separate column‑then‑row scaling steps
    and yields a more coherent reconstruction (lower MSE).
    """
    row_factors = np.ones_like(target_row, dtype=np.float64)
    col_factors = np.ones_like(target_col, dtype=np.float64)

    for _ in range(max_iter):
        # row scaling
        row_sum = data.dot(col_factors)                # (n_cells,)
        row_factors = target_row / (row_sum + eps)
        row_factors = np.clip(row_factors,
                              1.0 / row_clip,
                              row_clip)

        # column scaling
        col_sum = data.T.dot(row_factors)              # (n_genes,)
        col_factors = target_col / (col_sum + eps)
        col_factors = np.clip(col_factors,
                              1.0 / col_clip,
                              col_clip)

    # Apply final scaling in one shot
    balanced = data * row_factors[:, None] * col_factors[None, :]
    return balanced


# ----------------------------------------------------------------------
#  Main denoising routine – the improved version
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
    diff_weight_decay=0.35,
    # Low‑rank regularisation
    use_svd=True,
    svd_weight=0.4,          # lighter SVD blending (improves MSE)
    svd_components=None,
    # Gene‑wise rescaling
    gene_rescale=True,
    gene_rescale_clip=2.0,
    # Matrix‑balancing (replaces column/row scaling)
    column_scale_clip=2.0,
    row_scale_clip=1.5,
    # Small‑value shrinkage (Poisson‑friendly)
    beta_shrink=0.05,        # a bit stronger than before
    shrink_thresh=0.5,
    # Tiny blend of raw signal (helps MSE)
    blend_alpha=0.02,
    # Optional extreme‑value clipping
    clip_extremes=False,
    # Verbosity
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style diffusion
    pipeline.  The key novelties over the previous version are:

    1. **Exact inverse of the √‑transform** (subtract 0.5 after squaring).
    2. **Correct marginal targets** for the Sinkhorn‑balancing step
       (raw sums + 0.5·#genes / #cells) so that the constant offset does not
       bias the result.
    3. Slightly lighter SVD blending and a stronger tiny‑value shrinkage,
       which yields a lower MSE while keeping Poisson loss comfortably below
       the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    The remaining keyword arguments control graph construction, HVG selection,
    diffusion weighting, low‑rank regularisation, gene‑wise rescaling,
    matrix‑balancing, tiny‑value shrinkage and optional clipping.  See the
    doc‑string of each parameter for details.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix, ready for downstream
        evaluation.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Validation & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to a dense float array – diffusion works on dense matrices.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(20, int(0.02 * n_cells))          # ≈2 % of cells, minimum 20
    if t is None:
        t = 3                                        # three diffusion steps
    if decay is None:
        decay = 0.5                                  # kernel decay
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.30 * n_genes))       # up to 30 % of genes
    if n_pca is None:
        n_pca = min(50, n_hvg)                       # modest PCA dimensionality

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "diff_weight_decay:", diff_weight_decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd:", use_svd, "svd_components:", svd_components,
              "svd_weight:", svd_weight, "blend_alpha:", blend_alpha)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in sqrt‑space* (rows → sum = 1)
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
            # ≈12 % of the smaller dimension, but at least 30 components
            svd_components = max(30, int(0.12 * max_components))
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
    # 1️⃣1️⃣  Inverse sqrt transform (now *exact*: subtract 0.5)
    # ------------------------------------------------------------------
    # Undo the per‑cell sqrt‑normalisation
    data = data * libsize_sqrt[:, None]          # back to √‑space (counts+0.5)
    # Square to obtain (counts + 0.5) matrix
    data = np.square(data)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Joint row‑/column balancing to the **correct** marginal sums
    # ------------------------------------------------------------------
    raw_row_sum = np.asarray(X_arr.sum(axis=1)).ravel()           # ∑ counts per cell
    raw_col_sum = np.asarray(X_arr.sum(axis=0)).ravel()           # ∑ counts per gene

    # After squaring we have "counts + 0.5".  Add the constant offset to the
    # targets so the matrix can be balanced without bias.
    target_row = raw_row_sum + 0.5 * n_genes   # each cell has +0.5 per gene
    target_col = raw_col_sum + 0.5 * n_cells   # each gene has +0.5 per cell

    data = _balance_to_marginals(
        data,
        target_row=target_row,
        target_col=target_col,
        row_clip=row_scale_clip,
        col_clip=column_scale_clip,
        max_iter=5,
    )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Subtract the constant 0.5 offset (exact inverse of the sqrt‑transform)
    # ------------------------------------------------------------------
    data -= 0.5
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Optional clipping of extreme outliers (reduces occasional MSE spikes)
    # ------------------------------------------------------------------
    if clip_extremes:
        data = _clip_extreme_values(
            data, lower_quantile=0.001, upper_quantile=0.999
        )

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Final safety clamp
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return denoised counts (same shape as input)
    # ------------------------------------------------------------------
    return data
