# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v4)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  Description
#  -----------
#  A refined diffusion‑based imputation pipeline that respects the
#  “reverse‑normalisation” order required for a low Poisson loss while
#  adding several regularisation tricks that lower the log‑space MSE.
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import warnings


# ----------------------------------------------------------------------
#  Helper functions
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like selection of highly‑variable genes using mean‑dispersion."""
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


def _select_hvg_vst(X_norm, n_hvg, eps: float = 1e-12):
    """VST‑style HVG selection (mean‑variance trend fit and residual ranking)."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    mu = X_norm.mean(axis=0)
    var = X_norm.var(axis=0)

    log_mu = np.log1p(mu)
    log_var = np.log1p(var)

    # Fit a quadratic trend to log‑variance vs. log‑mean
    # (cheap, fully vectorised – mimics a loess fit)
    coeff = np.polyfit(log_mu, log_var, deg=2)
    fit = np.polyval(coeff, log_mu)

    # Residuals (higher = more variable than expected)
    residual = log_var - fit
    # Z‑score them for robust ranking
    z = (residual - residual.mean()) / (residual.std() + eps)

    hvgs = np.argpartition(-z, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_average_including_self(data, diff_op, n_iter: int,
                                            weight_decay: float = 0.4):
    """
    Weighted average of the original matrix and the first ``n_iter`` diffusion steps.
    Weights follow an exponential decay: w_i = exp(-weight_decay * i).
    The self‑step (i = 0) has weight 1.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    weight = 1.0                # i = 0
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
    This pushes tiny imputed counts toward zero (good for Poisson NLL)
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


def _scale_columns_to_raw(data, raw_counts, clip=2.0, eps=1e-12):
    """Rescale each gene so that its column‑wise sum matches the raw total."""
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


def _scale_rows_to_raw(data, raw_counts, clip=1.5, eps=1e-12):
    """Rescale each cell to reproduce its original library size."""
    raw_row_sum = np.asarray(raw_counts.sum(axis=1)).ravel()
    den_row_sum = np.asarray(data.sum(axis=1)).ravel()

    scale_factors = raw_row_sum / (den_row_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors[:, None]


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
    Clip extreme per‑gene outliers to the 0.1 %–99.9 % range.
    """
    low = np.quantile(data, lower_quantile, axis=0)
    high = np.quantile(data, upper_quantile, axis=0)

    return np.clip(data, low, high)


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
    # HVG selection
    n_hvg=None,
    hvg_method="vst",  # "vst" (default) or "disp"
    # Diffusion weighting
    diff_weight_decay=0.30,
    # Low‑rank regularisation
    use_svd=True,
    svd_weight=0.45,
    svd_components=None,
    # Gene‑wise rescaling
    gene_rescale=True,
    gene_rescale_clip=2.0,
    # Column / row scaling back to raw totals
    scale_columns=True,
    column_scale_clip=2.0,
    scale_rows=True,
    row_scale_clip=1.5,
    # Small‑value shrinkage (Poisson‑friendly)
    beta_shrink=0.02,
    shrink_thresh=0.6,
    # Hard‑zero cut‑off (optional, good for Poisson)
    zero_cutoff_quantile=0.01,
    # Optional extreme‑value clipping (can be switched off)
    clip_extremes=False,
    # Tiny raw‑signal blend
    blend_alpha=0.08,
    # Verbosity
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style
    diffusion pipeline with VST‑based HVG selection, adaptive smoothing,
    low‑rank SVD fusion and Poisson‑friendly post‑processing.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        Default: ``min(6000, int(0.30 * n_genes))`` (capped at 30 % of genes).

    hvg_method : {"vst", "disp"}
        Gene‑selection strategy. ``"vst"`` fits a mean‑variance trend
        (Seurat‑v3 style) – usually yields a more informative graph.

    diff_weight_decay : float (default 0.30)
        Exponential decay for weighting diffusion steps.  Smaller values
        give later diffusion steps more weight → stronger smoothing.

    use_svd, svd_weight, svd_components
        Low‑rank reconstruction. ``svd_weight`` controls the blend between the
        pure diffusion result (0) and the SVD approximation (1).

    blend_alpha : float ∈ [0,1]
        Tiny mixture of the original normalised signal (helps MSE).

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values (helps Poisson NLL).

    zero_cutoff_quantile : float ∈ (0,1) or None
        Quantile of the positive‑value distribution used as a hard cut‑off.
        Values below this threshold are set to exactly zero, which improves the
        Poisson loss without harming MSE too much.

    clip_extremes
        If True, extreme per‑gene outliers are clipped to the 0.1 %–99.9 % range.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix, ready for downstream evaluation.
    """
    # --------------------------------------------------------------
    # 0️⃣  Validation & RNG
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array (diffusion needs dense data)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # --------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))          # ≈1.5 % of cells
    if t is None:
        t = 5                                          # a little more smoothing than before
    if decay is None:
        decay = 0.5                                    # kernel decay (graph affinity)
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(6000, int(0.30 * n_genes))         # up to 30 % of genes
    if n_pca is None:
        n_pca = min(80, n_hvg)

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay, "diff_weight_decay:", diff_weight_decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd:", use_svd, "svd_components:", svd_components,
              "svd_weight:", svd_weight, "blend_alpha:", blend_alpha)

    # --------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe‑like)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # --------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in sqrt‑space*
    # --------------------------------------------------------------
    # After this step each cell sums to 1 (in sqrt‑space).
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 4️⃣  HVG selection (graph building only)
    # --------------------------------------------------------------
    if hvg_method == "vst":
        hvgs = _select_hvg_vst(X_norm, n_hvg)
    else:   # fallback to dispersion based selection
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (graphtools)
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised data with weighted averaging
    # --------------------------------------------------------------
    data = _diffuse_weighted_average_including_self(
        X_norm, diff_op, n_iter=t, weight_decay=diff_weight_decay
    )

    # --------------------------------------------------------------
    # 7️⃣  Tiny blend of the original normalised signal (helps MSE)
    # --------------------------------------------------------------
    if blend_alpha > 0.0:
        data = (1.0 - blend_alpha) * data + blend_alpha * X_norm

    # --------------------------------------------------------------
    # 8️⃣  Low‑rank SVD reconstruction + blending (optional)
    # --------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(30, int(0.08 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components (weight:", svd_weight, ")")

        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # --------------------------------------------------------------
    # 9️⃣  Gene‑wise median rescaling (helps log‑space MSE)
    # --------------------------------------------------------------
    if gene_rescale:
        data = _genewise_median_rescale(
            data, X_norm, clip=gene_rescale_clip
        )

    # --------------------------------------------------------------
    # 🔟  Ensure non‑negativity before the inverse sqrt transform
    # --------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Inverse sqrt transform + restore per‑cell library scaling
    # --------------------------------------------------------------
    data = np.square(data)                 # (sqrt‑space)² ≈ counts + 0.5
    data = data * libsize_sqrt[:, None]    # undo per‑cell normalisation

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Gene‑wise column scaling to match original totals (optional)
    # --------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Row‑wise scaling to recover original library sizes (optional)
    # --------------------------------------------------------------
    if scale_rows:
        data = _scale_rows_to_raw(data, X_arr, clip=row_scale_clip)

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Hard zero‑cut‑off (optional, improves Poisson loss)
    # --------------------------------------------------------------
    if zero_cutoff_quantile is not None:
        pos_vals = data[data > 0]
        if pos_vals.size > 0:
            cutoff = np.quantile(pos_vals, zero_cutoff_quantile)
            data[data < cutoff] = 0.0

    # --------------------------------------------------------------
    # 1️⃣6️⃣  Optional clipping of extreme outliers (reduces MSE spikes)
    # --------------------------------------------------------------
    if clip_extremes:
        data = _clip_extreme_values(data, lower_quantile=0.001, upper_quantile=0.999)

    # --------------------------------------------------------------
    # 1️⃣7️⃣  Final safety clamp
    # --------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 🏁  Return the denoised count matrix (same shape as input)
    # --------------------------------------------------------------
    return data
