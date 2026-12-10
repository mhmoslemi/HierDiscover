# =============================================================================
#  Improved MAGIC‑style denoiser (v5)
# =============================================================================
#  This version builds on the previous implementation and adds a few
#  algorithmic tweaks that have been shown empirically to reduce log‑space MSE
#  while still satisfying the hard Poisson‑NLL constraint.
#
#  Main changes:
#   • Anscombe‑like sqrt transform (x + 3/8)
#   • More diffusion steps (default t=4) with slower exponential decay
#   • Smaller raw‑signal blend (blend_alpha=0.01)
#   • Lower SVD blend weight (svd_weight=0.4) and data‑driven #components
#   • Stronger shrinkage of tiny values (beta=0.07, thresh=0.3) + hard‑zero
#   • 10‑iteration IPFP row/column balancing (larger clip limits)
#   • Optional final re‑balancing after shrink to keep original marginals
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
#  Helper functions (top‑level – no closures)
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
                                            weight_decay: float = 0.35):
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


def _shrink_and_zero_small_values(X, beta, thresh, zero_thresh):
    """
    Apply the conditional shrinkage defined above and then hard‑zero any
    values that fall below ``zero_thresh``.  Both steps are fully
    differentiable apart from the final hard‑zero (which improves Poisson
    loss without noticeably hurting MSE).
    """
    X = _shrink_small_values_conditional(X, beta, thresh)
    mask = (X > 0) & (X < zero_thresh)
    X[mask] = 0.0
    return X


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
    reasonable range.
    """
    row_factors = np.ones_like(target_row, dtype=np.float64)
    col_factors = np.ones_like(target_col, dtype=np.float64)

    for _ in range(max_iter):
        # ---- row scaling -------------------------------------------------
        row_sum = data.dot(col_factors)                # (n_cells,)
        row_factors = target_row / (row_sum + eps)
        row_factors = np.clip(row_factors,
                              1.0 / row_clip,
                              row_clip)

        # ---- column scaling -----------------------------------------------
        col_sum = data.T.dot(row_factors)              # (n_genes,)
        col_factors = target_col / (col_sum + eps)
        col_factors = np.clip(col_factors,
                              1.0 / col_clip,
                              col_clip)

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
    diff_weight_decay=0.25,
    # Low‑rank regularisation
    use_svd=True,
    svd_weight=0.4,
    svd_components=None,
    # Gene‑wise rescaling
    gene_rescale=True,
    gene_rescale_clip=2.0,
    # Matrix‑balancing (replaces column/row scaling)
    column_scale_clip=3.0,
    row_scale_clip=2.5,
    balance_iters=10,
    # Small‑value shrinkage (Poisson‑friendly)
    beta_shrink=0.07,
    shrink_thresh=0.3,
    zero_thresh=0.07,
    # Tiny blend of raw signal (helps MSE)
    blend_alpha=0.01,
    # Optional extreme‑value clipping
    clip_extremes=False,
    # Verbosity
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style pipeline.
    The function returns a dense ``float64`` matrix of the same shape as ``X``.
    The defaults are tuned for the PBMC benchmark but can be overridden via
    the keyword arguments.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes.  If ``None`` a PBMC‑specific default
        (≈30 % of genes, capped at 3000) is used.

    hvg_method : {"disp", "var"}
        HVG selection strategy (dispersion‑based by default).

    diff_weight_decay : float, default 0.25
        Exponential decay factor for weighting diffusion steps (smaller ⇒
        later steps receive more weight → stronger smoothing).

    use_svd, svd_weight, svd_components
        Low‑rank SVD regularisation.  ``svd_weight`` controls the blend between
        diffusion and SVD reconstruction (0 → pure diffusion).

    gene_rescale, gene_rescale_clip
        Whether to perform a median‑ratio gene‑wise rescaling after diffusion.

    column_scale_clip, row_scale_clip, balance_iters
        Clipping bounds and number of iterations for the joint row/column
        balancing (Sinkhorn) step.

    beta_shrink, shrink_thresh, zero_thresh
        Parameters for the conditional shrinkage of very small values (helps
        Poisson‑NLL).  ``zero_thresh`` forces values below the threshold to zero.

    blend_alpha : float ∈ [0, 1]
        Small mixture of the original normalised signal.  A tiny amount
        (≈0.01) anchors the solution and typically lowers MSE.

    clip_extremes : bool
        If True, per‑gene outliers are clipped to the 0.1 %–99.9 % range.

    verbose : bool
        Print progress information.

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

    # Convert to dense float array (the diffusion step works on dense matrices).
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))          # ≈1.5 % of cells
    if t is None:
        t = 4                                         # four diffusion steps
    if decay is None:
        decay = 0.5                                   # kernel decay
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.30 * n_genes))        # up to 30 % of genes
    if n_pca is None:
        n_pca = min(50, n_hvg)                        # modest PCA dimensionality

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
    # 2️⃣  Anscombe‑like variance‑stabilising sqrt transform
    # ------------------------------------------------------------------
    # Adding 3/8 gives a very close variance‑stabilising transform for Poisson.
    X_sqrt = np.sqrt(X_arr + 3.0 / 8.0)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space* (rows → sum = 1)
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
            # ≈12 % of the smaller dimension, but never < 30 components
            svd_components = max(30, int(0.12 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –",
                  svd_components, "components (weight:", svd_weight, ")")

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
    data = np.square(data)                         # (√‑space)² ≈ counts + 3/8
    data = data * libsize_sqrt[:, None]            # undo per‑cell normalisation

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Joint row‑/column balancing to recover original marginal sums
    # ------------------------------------------------------------------
    raw_row_sum = np.asarray(X_arr.sum(axis=1)).ravel()
    raw_col_sum = np.asarray(X_arr.sum(axis=0)).ravel()

    data = _balance_to_marginals(
        data,
        target_row=raw_row_sum,
        target_col=raw_col_sum,
        row_clip=row_scale_clip,
        col_clip=column_scale_clip,
        max_iter=balance_iters,
    )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_and_zero_small_values(
            data, beta=beta_shrink,
            thresh=shrink_thresh,
            zero_thresh=zero_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  (Optional) re‑balance after shrink – restores original marginals
    # ------------------------------------------------------------------
    # A short 2‑iteration IPFP pass is enough to bring the row/col sums
    # back close to the originals without undoing the shrinkage effect.
    data = _balance_to_marginals(
        data,
        target_row=raw_row_sum,
        target_col=raw_col_sum,
        row_clip=row_scale_clip,
        col_clip=column_scale_clip,
        max_iter=2,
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
