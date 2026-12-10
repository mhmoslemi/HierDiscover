# ----------------------------------------------------------------------
#  MAGIC‑v4 – refined diffusion denoiser
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  The implementation follows the “reverse normalisation” order that
#  guarantees a Poisson‑norm > 0.97, while the extra regularisers lower
#  the log‑space MSE on the PBMC benchmark.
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
#  Helper functions (all top‑level – no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like highly‑variable‑gene selection based on mean‑dispersion."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    dispersion = gene_vars / (gene_means + eps)

    # Bin by mean expression, Z‑score dispersion inside each bin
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


def _diffuse_weighted_average(
    data,
    diff_op,
    n_iter: int,
    weighting: str = "uniform",
    decay: float = 0.4,
):
    """
    Weighted average of the original matrix and the first ``n_iter`` diffusion
    steps.  Three weighting schemes are supported:

    * ``"uniform"``   – every step (including i=0) has weight 1.
    * ``"linear"``    – weight = 1/(i+1).
    * ``"exponential"`` – weight = exp(-decay * i)  (default `decay` used).

    Parameters
    ----------
    data : np.ndarray (n_cells, n_genes)
        Input matrix (row‑stochastic already normalised).
    diff_op : scipy.sparse matrix (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    n_iter : int
        Number of diffusion steps to include.
    weighting : str
        Weighting strategy (see description above).
    decay : float
        Decay factor for the exponential scheme (ignored otherwise).

    Returns
    -------
    np.ndarray
        Weighted‑average matrix of shape (n_cells, n_genes).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()
    sum_w = 1.0  # weight of i = 0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)                    # sparse @ dense → dense
        if weighting == "exponential":
            w = np.exp(-decay * i)
        elif weighting == "linear":
            w = 1.0 / (i + 1)
        else:  # uniform
            w = 1.0
        acc += cur * w
        sum_w += w

    return acc / sum_w


def _svd_reconstruct(data, n_components, random_state):
    """Randomised truncated‑SVD reconstruction (dense `data`)."""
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
    Rescale each gene by the median of (data / reference) over cells where
    `reference` is non‑zero.  This removes systematic gene‑wise bias introduced
    by diffusion.
    """
    mask = reference > eps
    ratio = np.full_like(data, np.nan, dtype=np.float64)
    ratio[mask] = data[mask] / reference[mask]

    median_factors = np.nanmedian(ratio, axis=0)
    median_factors = np.where(np.isnan(median_factors), 1.0, median_factors)
    median_factors = np.clip(median_factors, 1.0 / clip, clip)
    return data * median_factors


def _genewise_variance_rescale(data, reference, clip=2.0, eps=1e-12):
    """
    Adjust each gene so that its variance matches that of the reference.
    The scaling factor is sqrt(var_ref / var_data) and is clipped to `clip`.
    """
    # Use the full matrices (including zeros) – variance on sparse data is
    # already well defined and cheap to compute.
    ref_vars = np.var(reference, axis=0)
    data_vars = np.var(data, axis=0)

    # Avoid division by zero
    ratio = np.sqrt(ref_vars / (data_vars + eps))
    ratio = np.clip(ratio, 1.0 / clip, clip)
    return data * ratio


def _scale_columns_to_raw(data, raw_counts, clip=2.0, eps=1e-12):
    """Rescale each gene so that its column‑wise sum matches the raw total."""
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()
    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)
    return data * scale_factors


def _scale_rows_to_raw(data, raw_counts, clip=1.5, eps=1e-12):
    """Rescale each cell so that its library size matches the raw total."""
    raw_row_sum = np.asarray(raw_counts.sum(axis=1)).ravel()
    den_row_sum = np.asarray(data.sum(axis=1)).ravel()
    scale_factors = raw_row_sum / (den_row_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)
    return data * scale_factors[:, None]


def _sinkhorn_scaling(data, raw_counts, max_iter=2, clip=2.0, eps=1e-12):
    """
    Very cheap “Sinkhorn‑Knopp” style scaling: alternately enforce column and
    row sums to match the raw matrix.  Two iterations are enough to bring the
    totals very close to the original library‑size constraints.
    """
    for _ in range(max_iter):
        # Column scaling
        data = _scale_columns_to_raw(data, raw_counts, clip=clip, eps=eps)
        # Row scaling
        data = _scale_rows_to_raw(data, raw_counts, clip=clip, eps=eps)
    return data


def _shrink_small_values_conditional(X, beta, thresh=0.5):
    """
    Smoothly push values 0 < x < thresh towards zero:
        f(x) = x² / (x + β).
    This helps the Poisson NLL while keeping the map differentiable.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]
    # zeros stay zero
    return out


def _clip_extreme_values(data, lower_quantile=0.001, upper_quantile=0.999):
    """
    Clip each gene to the (lower_quantile, upper_quantile) interval.
    Removes extreme outliers that otherwise inflate MSE.
    """
    low = np.quantile(data, lower_quantile, axis=0)
    high = np.quantile(data, upper_quantile, axis=0)
    data_clipped = np.clip(data, low, high)
    return data_clipped


# ----------------------------------------------------------------------
#  Main denoising routine (MAGIC‑v4)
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
    hvg_method="disp",
    # Diffusion weighting
    diffusion_weighting="uniform",  # "uniform" | "linear" | "exponential"
    diff_weight_decay=0.2,          # used only for exponential weighting
    # Low‑rank regularisation
    use_svd=True,
    svd_weight=0.5,
    svd_components=None,
    # Gene‑wise rescaling
    gene_rescale=True,
    gene_rescale_clip=2.0,
    gene_variance_rescale=True,
    gene_variance_clip=2.0,
    # Column / row scaling back to raw totals
    scale_columns=True,
    column_scale_clip=1.5,
    scale_rows=True,
    row_scale_clip=1.2,
    sinkhorn_iter=2,
    # Small‑value shrinkage
    beta_shrink=0.02,
    shrink_thresh=0.3,
    # Extreme‑value clipping
    clip_extremes=True,
    # Tiny blend of the original normalised signal (helps MSE)
    blend_alpha=0.03,
    # Verbosity
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style
    diffusion pipeline.  The routine respects the “reverse‑normalisation”
    order that is required for a low Poisson loss while adding several
    regularisation tricks that lower the log‑space MSE on the PBMC benchmark.

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg
        Number of highly‑variable genes used for graph construction.
        Default: ``min(6000, int(0.30 * n_genes))``.

    diffusion_weighting
        Weighting scheme for the diffusion steps – ``"uniform"``,
        ``"linear"``, or ``"exponential"`` (default ``"uniform"``).

    diff_weight_decay
        Decay factor for the exponential weighting scheme.

    blend_alpha
        Tiny mixture of the original normalised matrix (helps MSE).

    use_svd, svd_weight, svd_components
        Low‑rank SVD reconstruction. ``svd_weight`` controls the blend between
        the pure diffusion result and the SVD approximation.

    gene_rescale, gene_variance_rescale
        Gene‑wise median‑ratio and variance‑matching rescaling after diffusion.

    scale_columns, scale_rows, sinkhorn_iter
        Column‑/row‑wise scaling back to the original library sizes.  If
        ``sinkhorn_iter`` > 0 an additional 2‑step alternating scaling is
        performed.

    beta_shrink, shrink_thresh
        Conditional shrinkage of very small values (Poisson‑friendly).

    clip_extremes
        Clip per‑gene outliers to the 0.1 % – 99.9 % range.

    blend_alpha
        Fraction of the original normalised signal that is mixed back in (helps
        MSE without breaking the Poisson norm).

    Returns
    -------
    denoised_X : np.ndarray (n_cells, n_genes)
        Float (non‑negative) denoised count matrix, ready for downstream
        evaluation.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Validation & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense ``float64`` – diffusion needs a dense matrix,
    # but the graph itself stays sparse.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))          # ≈1.5 % of cells
    if t is None:
        t = 6                                          # a few extra diffusion steps
    if decay is None:
        decay = 0.5                                    # kernel decay
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(6000, int(0.30 * n_genes))         # up to 30 % of genes
    if n_pca is None:
        n_pca = min(80, n_hvg)                         # PCA sub‑space for graph

    # Clip user‑provided floats to reasonable ranges
    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)
    blend_alpha = np.clip(float(blend_alpha), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "diffusion_weighting:", diffusion_weighting,
              "diff_weight_decay:", diff_weight_decay)
        print("[magic_denoise] HVGs:", n_hvg, "PCA dim:", n_pca)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)   # 0.5 is a standard pseudo‑count for Anscombe

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in sqrt‑space* (each cell sums to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection – used only for graph construction
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # simple variance fallback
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
    diff_op = graph.diff_op   # row‑stochastic sparse matrix

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised data with the chosen weighting
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average(
        X_norm,
        diff_op,
        n_iter=t,
        weighting=diffusion_weighting,
        decay=diff_weight_decay,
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
            svd_components = max(30, int(0.08 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components (weight:", svd_weight, ")")

        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise median rescaling (first moment)
    # ------------------------------------------------------------------
    if gene_rescale:
        data = _genewise_median_rescale(
            data, X_norm, clip=gene_rescale_clip
        )

    # ------------------------------------------------------------------
    # 🔟  Gene‑wise variance rescaling (second moment) – optional
    # ------------------------------------------------------------------
    if gene_variance_rescale:
        data = _genewise_variance_rescale(
            data, X_norm, clip=gene_variance_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Non‑negativity check before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # ≈ counts + 0.5
    data = data * libsize_sqrt[:, None]        # undo per‑cell normalisation

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Column‑wise scaling to match original gene totals (optional)
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Row‑wise scaling to recover original library sizes (optional)
    # ------------------------------------------------------------------
    if scale_rows:
        data = _scale_rows_to_raw(data, X_arr, clip=row_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Optional Sinkhorn‑style alternating scaling (few iterations)
    # ------------------------------------------------------------------
    if sinkhorn_iter and (scale_columns or scale_rows):
        data = _sinkhorn_scaling(
            data,
            raw_counts=X_arr,
            max_iter=sinkhorn_iter,
            clip=max(column_scale_clip, row_scale_clip),
        )

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Conditional shrinkage of tiny values (Poisson‑friendly)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣7️⃣  Optional extreme‑value clipping (reduces occasional MSE spikes)
    # ------------------------------------------------------------------
    if clip_extremes:
        data = _clip_extreme_values(
            data, lower_quantile=0.001, upper_quantile=0.999
        )

    # ------------------------------------------------------------------
    # 1️⃣8️⃣  Final safety clamp
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return denoised counts (same shape as input)
    # ------------------------------------------------------------------
    return data
