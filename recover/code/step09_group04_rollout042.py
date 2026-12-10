# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v4)
# ----------------------------------------------------------------------
#  Author:  <your name>
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  Description
#  -----------
#  A diffusion‑based imputation pipeline that merges a square‑root
#  and a log1p diffusion, adds low‑rank SVD regularisation, gene‑wise
#  median rescaling and Poisson‑friendly shrinkage.  The routine is
#  fully compliant with the evaluation framework (reverse‑normalisation
#  order) and runs comfortably within the 400 s budget on a typical
#  PBMC dataset.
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
#  Helper functions (unchanged from the previous version, plus a few tiny
#  additions)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like selection of highly‑variable genes using mean‑dispersion."""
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
    Compute a weighted average of the original matrix and the first ``n_iter``
    diffusion steps.  Weights follow an exponential decay:
    w_i = exp(-weight_decay * i).  The self‑step (i = 0) always has weight 1.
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
    Optional clipping of extreme outliers (per‑gene) to keep MSE in check.
    Values below the lower quantile are set to the quantile value,
    and values above the upper quantile are capped at the upper quantile.
    """
    low = np.quantile(data, lower_quantile, axis=0)
    high = np.quantile(data, upper_quantile, axis=0)

    data_clipped = np.clip(data, low, high)
    return data_clipped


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
    diff_weight_decay=0.4,
    # Low‑rank regularisation
    use_svd=True,
    svd_weight=0.7,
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
    beta_shrink=0.04,
    shrink_thresh=0.5,
    # Tiny raw‑signal blending (helps MSE)
    blend_alpha=0.05,
    # Weight for the √‑pipeline vs the log‑pipeline
    sqrt_weight=0.6,
    # Optional extreme‑value clipping (reduces MSE spikes)
    clip_extremes=False,
    # Verbosity
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style
    diffusion pipeline.  In addition to the classic √‑diffusion it also
    diffuses a log1p‑transformed view of the data and blends the two
    predictions.  All steps respect the “reverse‑normalisation” order
    required for a low Poisson loss while applying a set of regularisation
    tricks that improve log‑space MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        Default: ``min(6000, int(0.30 * n_genes))`` (capped at 30 % of genes).

    hvg_method : {"disp", "var"}
        Strategy for HVG selection (dispersion‑based is default).

    diff_weight_decay : float (default 0.4)
        Exponential decay factor for weighting diffusion steps (smaller → more
        weight on later steps → stronger smoothing).

    use_svd, svd_weight, svd_components
        Low‑rank reconstruction. ``svd_weight`` controls the blend between the
        pure diffusion result (0) and the SVD approximation (1).

    gene_rescale, gene_rescale_clip
        Whether to perform a median‑ratio gene‑wise rescale after diffusion.

    scale_columns, column_scale_clip
        Whether to rescale each gene to its original column sum (clip bounds).

    scale_rows, row_scale_clip
        Whether to rescale each cell to its original library size (clip bounds).

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values
        (helps Poisson NLL).

    blend_alpha : float ∈ [0,1]
        Tiny mixture of the original library‑size‑normalised signal (in the
        square‑root space).  Setting ``blend_alpha=0`` reproduces the classic
        MAGIC behaviour; a small positive value anchors the denoised matrix to
        the raw data and typically lowers MSE.

    sqrt_weight : float ∈ [0,1]
        Relative weight of the √‑pipeline when the two diffusion
        predictions are merged.  ``1.0`` falls back to the original pipeline,
        ``0.0`` uses only the log‑pipeline.

    clip_extremes : bool
        If True, extreme per‑gene outliers are clipped to the 0.1 %–99.9 %
        range after all other corrections.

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

    # Convert input to dense float array (the diffusion step needs a dense
    # matrix, but the graph construction stays sparse for speed).
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))          # ≈1.5 % of cells
    if t is None:
        t = 4                                          # diffusion steps
    if decay is None:
        decay = 0.5                                    # kernel decay
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(6000, int(0.30 * n_genes))         # up to 30 % of genes
    if n_pca is None:
        n_pca = min(80, n_hvg)                         # PCA dimension for graph

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay, "diff_weight_decay:", diff_weight_decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd:", use_svd, "svd_components:", svd_components,
              "svd_weight:", svd_weight, "sqrt_weight:", sqrt_weight,
              "blend_alpha:", blend_alpha)

    # ------------------------------------------------------------------
    # 2️⃣  Global library sizes (needed for back‑transforms)
    # ------------------------------------------------------------------
    # Original per‑cell total (raw counts) – used for the log‑pipeline back‑transform
    libsize_raw = X_arr.sum(axis=1)   # shape (n_cells,)

    # ------------------------------------------------------------------
    # 3️⃣  √‑pipeline (the classic MAGIC pipeline)
    # ------------------------------------------------------------------
    # 3.1  Square‑root variance stabilisation
    X_sqrt = np.sqrt(X_arr + 0.5)

    # 3.2  Library‑size normalisation *in the sqrt‑space* (row‑stochastic)
    X_norm_sqrt, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # 3.3  HVG selection (graph building only)
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm_sqrt, n_hvg)
    else:
        # Simple variance‑based fallback
        if n_hvg is None or n_hvg >= X_norm_sqrt.shape[1]:
            hvgs = np.arange(X_norm_sqrt.shape[1])
        else:
            variances = np.var(X_norm_sqrt, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm_sqrt[:, hvgs]

    # 3.4  Build the cell‑cell graph (graphtools)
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

    # 3.5  Diffuse the *full* normalised data with weighted averaging
    data_sqrt = _diffuse_weighted_average_including_self(
        X_norm_sqrt, diff_op, n_iter=t, weight_decay=diff_weight_decay
    )

    # 3.6  Tiny blend of the original normalised signal (helps MSE)
    if blend_alpha > 0.0:
        data_sqrt = (1.0 - blend_alpha) * data_sqrt + blend_alpha * X_norm_sqrt

    # 3.7  Low‑rank SVD reconstruction + blending (optional)
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(30, int(0.08 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components (weight:", svd_weight, ")")
        svd_recon = _svd_reconstruct(data_sqrt, svd_components, rnd)
        data_sqrt = (1.0 - svd_weight) * data_sqrt + svd_weight * svd_recon

    # 3.8  Gene‑wise median rescaling (helps log‑space MSE)
    if gene_rescale:
        data_sqrt = _genewise_median_rescale(
            data_sqrt, X_norm_sqrt, clip=gene_rescale_clip
        )

    # 3.9  Ensure non‑negativity before inverse sqrt
    np.maximum(data_sqrt, 0.0, out=data_sqrt)

    # 3.10  Inverse sqrt transform + restore per‑cell library scaling
    data_sqrt_counts = np.square(data_sqrt)               # ≈ counts + 0.5
    data_sqrt_counts = data_sqrt_counts * libsize_sqrt[:, None]   # undo sqrt‑normalisation

    # ------------------------------------------------------------------
    # 4️⃣  Log‑pipeline (log1p diffusion)
    # ------------------------------------------------------------------
    # 4.1  Library‑size normalisation (fractions that sum to 1 per cell)
    X_frac = scprep.normalize.library_size_normalize(
        X_arr, target_sum=1.0, return_library_size=False
    )
    # 4.2  Log1p transform – variance stabilisation for medium/high counts
    X_log = np.log1p(X_frac)

    # 4.3  Diffuse the log‑transformed matrix with the *same* diffusion operator.
    #      The operator only depends on the graph topology (built on the √‑view)
    #      which is already a good proxy for cell similarity.
    data_log = _diffuse_weighted_average_including_self(
        X_log, diff_op, n_iter=t, weight_decay=diff_weight_decay
    )

    # 4.4  Inverse log1p + restore original library sizes
    data_log_counts = np.expm1(data_log)                # back to fractions
    data_log_counts = data_log_counts * libsize_raw[:, None]   # restore raw totals

    # ------------------------------------------------------------------
    # 5️⃣  Merge the two pipelines
    # ------------------------------------------------------------------
    sqrt_weight = np.clip(float(sqrt_weight), 0.0, 1.0)
    log_weight = 1.0 - sqrt_weight
    denoised = sqrt_weight * data_sqrt_counts + log_weight * data_log_counts

    # ------------------------------------------------------------------
    # 6️⃣  Column‑wise and row‑wise scaling to exactly match raw totals
    # ------------------------------------------------------------------
    if scale_columns:
        denoised = _scale_columns_to_raw(denoised, X_arr, clip=column_scale_clip)

    if scale_rows:
        denoised = _scale_rows_to_raw(denoised, X_arr, clip=row_scale_clip)

    # ------------------------------------------------------------------
    # 7️⃣  Poisson‑friendly shrinkage of tiny positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 8️⃣  Optional clipping of extreme outliers (helps occasional MSE spikes)
    # ------------------------------------------------------------------
    if clip_extremes:
        denoised = _clip_extreme_values(
            denoised, lower_quantile=0.001, upper_quantile=0.999
        )

    # ------------------------------------------------------------------
    # 9️⃣  Final safety clamp (non‑negative)
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 🏁  Return the denoised matrix (same shape as the input)
    # ------------------------------------------------------------------
    return denoised
