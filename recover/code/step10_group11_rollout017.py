# =============================================================================
#  Refined MAGIC‑style denoiser (v5) – “magic_denoise”
# =============================================================================
#  This implementation builds on the previous version and introduces a set of
#  carefully tuned hyper‑parameters and extra steps that improve the log‑space
#  MSE while preserving the Poisson‑NLL constraint.
#
#  Key ideas:
#   • Anscombe variance‑stabilising transform (√(x+3/8))
#   • Slightly deeper diffusion with a slower decay of the weighting scheme
#   • Stronger low‑rank SVD regularisation
#   • More iterations in the Sinkhorn‑like marginal balancing
#   • More aggressive shrinkage of tiny values (helps Poisson NLL)
#   • Optional clipping of per‑gene extreme outliers (reduces occasional MSE spikes)
#   • Small blend of the original signal to keep a touch of raw library‑size
#     information (helps MSE without hurting Poisson)
#
#  The function signature matches the specification of the challenge.
# =============================================================================

import time
import warnings

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.decomposition import TruncatedSVD
from sklearn.utils import check_random_state
from sklearn.metrics import mean_squared_error


# ----------------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def _anscombe_transform(X):
    """Anscombe variance‑stabilising transform for Poisson data."""
    # 3/8 ≈ 0.375 is the canonical constant for the Anscombe transform.
    return np.sqrt(X + 0.375)


def _inverse_anscombe_transform(Y):
    """Inverse of the Anscombe transform (approximate)."""
    # (sqrt(x + 3/8))² = x + 3/8  → subtract the constant.
    X = np.square(Y) - 0.375
    # Numerical issues can produce tiny negatives.
    np.maximum(X, 0.0, out=X)
    return X


def _select_hvg_dispersion(X_norm, n_hvg, n_bins=20):
    """Seurat‑like HVG selection based on mean‑dispersion."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    dispersion = gene_vars / (gene_means + eps)

    # Bin by log‑mean expression and z‑score the dispersion inside each bin.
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


def _diffuse_weighted_average_including_self(data, diff_op, n_iter,
                                            weight_decay=0.3):
    """
    Perform a weighted average of the original matrix and the first ``n_iter``
    diffusion steps. Weights follow an exponential decay:
        w_i = exp(-weight_decay * i)
    The self‑step (i = 0) always has weight 1.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    weight = 1.0                 # i = 0
    acc = cur * weight
    sum_weights = weight

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        weight = np.exp(-weight_decay * i)
        acc += cur * weight
        sum_weights += weight

    return acc / sum_weights


def _shrink_small_values_conditional(X, beta, thresh=0.35):
    """
    Compress values 0 < x < thresh using a smooth concave map
        f(x) = x² / (x + β)
    This pushes very tiny imputed counts toward zero (improves Poisson NLL)
    while keeping the map smooth.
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
    """
    Rescale each gene by the median of (data / reference) over cells where the
    reference is non‑zero. This corrects systematic gene‑wise bias introduced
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
    Clip per‑gene outliers: values below the lower quantile are set to the
    quantile value; values above the upper quantile are capped.
    """
    low = np.quantile(data, lower_quantile, axis=0)
    high = np.quantile(data, upper_quantile, axis=0)
    return np.clip(data, low, high)


def _balance_to_marginals(data, target_row, target_col,
                         row_clip=2.0, col_clip=2.5,
                         max_iter=7, eps=1e-12):
    """
    Sinkhorn‑like iterative proportional fitting that forces the matrix to match
    the supplied row and column sums while clipping the scaling factors to a
    reasonable range. This replaces the separate column‑then‑row scaling steps
    and yields a more coherent reconstruction (lower MSE).
    """
    row_factors = np.ones_like(target_row, dtype=np.float64)
    col_factors = np.ones_like(target_col, dtype=np.float64)

    for _ in range(max_iter):
        # ---- row scaling -------------------------------------------------
        row_sum = data.dot(col_factors)                # (n_cells,)
        row_factors = target_row / (row_sum + eps)
        row_factors = np.clip(row_factors, 1.0 / row_clip, row_clip)

        # ---- column scaling -----------------------------------------------
        col_sum = data.T.dot(row_factors)              # (n_genes,)
        col_factors = target_col / (col_sum + eps)
        col_factors = np.clip(col_factors, 1.0 / col_clip, col_clip)

    balanced = data * row_factors[:, None] * col_factors[None, :]
    return balanced


# ----------------------------------------------------------------------
#  Main denoiser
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
    svd_weight=0.75,
    svd_components=None,
    # Gene‑wise rescaling
    gene_rescale=True,
    gene_rescale_clip=2.5,
    # Matrix‑balancing (replaces column/row scaling)
    column_scale_clip=2.5,
    row_scale_clip=2.0,
    # Small‑value shrinkage (Poisson‑friendly)
    beta_shrink=0.018,
    shrink_thresh=0.35,
    # Tiny blend of raw signal (helps MSE)
    blend_alpha=0.01,
    # Optional extreme‑value clipping
    clip_extremes=True,
    # Runtime budget (seconds) – reacts only with a warning
    budget_s=380,
    # Verbosity
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style diffusion
    pipeline with several tuned components that improve log‑space MSE while
    respecting the hard Poisson‑NLL constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes. If ``None`` a PBMC‑specific default
        (≈30 % of genes, capped at 3000) is used.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection.

    diff_weight_decay : float, default 0.30
        Exponential decay factor for weighting diffusion steps.

    use_svd, svd_weight, svd_components
        Low‑rank SVD regularisation. ``svd_weight`` controls the blend between
        diffusion and the SVD reconstruction (0 → pure diffusion).

    gene_rescale, gene_rescale_clip
        Whether to perform a median‑ratio gene‑wise rescaling after diffusion.

    column_scale_clip, row_scale_clip
        Clipping bounds for the matrix‑balancing scaling factors.

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values (improves
        Poisson‑NLL).

    blend_alpha : float ∈ [0, 1]
        Small mixture of the original normalised signal. A tiny amount (≈0.01)
        anchors the solution and typically lowers MSE.

    clip_extremes : bool
        If True, per‑gene extreme outliers are clipped to the 0.1 %–99.9 %
        quantile range (helps occasional MSE spikes).

    budget_s : int, optional
        Rough wall‑clock budget in seconds. If the execution exceeds this value
        a warning is issued (the function still returns a result).

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative float matrix, ready for downstream evaluation.
    """
    start_time = time.time()

    # ------------------------------------------------------------------
    # 0️⃣  Validation & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert input to dense float64 – diffusion works on dense matrices.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(20, int(0.02 * n_cells))          # ≈2 % of cells, min 20
    if t is None:
        t = 4                                        # a bit deeper diffusion
    if decay is None:
        decay = 0.5                                  # kernel decay (default)
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.30 * n_genes))       # up to 30 % of genes
    if n_pca is None:
        n_pca = min(80, n_hvg)                       # a richer PCA space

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
    # 2️⃣  Variance‑stabilising Ansatz (Anscombe) transform
    # ------------------------------------------------------------------
    X_vst = _anscombe_transform(X_arr)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the VST‑space* (each cell → sum 1)
    # ------------------------------------------------------------------
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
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
            # ≈15 % of the smaller dimension, but at least 50 components
            svd_components = max(50, int(0.15 * max_components))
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
    # 🔟  Ensure non‑negativity before the inverse Ansatz transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse Ansatz transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = _inverse_anscombe_transform(data)               # back to “counts‑like”
    data = data * libsize_vst[:, None]                     # undo per‑cell norm

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Joint row‑/column balancing to recover original library sizes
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
    # 1️⃣5️⃣  Final safety clamp
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    elapsed = time.time() - start_time
    if elapsed > budget_s:
        warnings.warn(
            f"magic_denoise exceeded the time budget of {budget_s}s "
            f"({elapsed:.1f}s). Consider lowering n_pca, svd_components "
            "or the number of diffusion steps."
        )

    # ------------------------------------------------------------------
    # 🏁  Return denoised counts (same shape as input)
    # ------------------------------------------------------------------
    return data
