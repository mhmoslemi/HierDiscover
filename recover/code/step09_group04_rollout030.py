# ----------------------------------------------------------------------
#  Refactored MAGIC‑style denoiser (v4)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  Description
#  -----------
#  A diffusion‑based imputation pipeline that (i) variance‑scales genes before
#  graph construction, (ii) uses a correctly ordered inverse‑sqrt transform,
#  (iii) optionally blends an NMF low‑rank reconstruction, and (iv) applies a
#  gentler shrinkage of tiny values.  The defaults are tuned for the PBMC
#  benchmark and respect the strict Poisson‑loss constraint.
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD, NMF
import warnings


# ----------------------------------------------------------------------
#  Helper functions
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like highly‑variable‑gene selection (dispersion based)."""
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
    """Weighted average of the original matrix and the first ``n_iter`` diffusion
    steps.  Weights follow an exponential decay: w_i = exp(-weight_decay * i),
    with w_0 = 1 (the self‑step)."""
    if n_iter <= 0:
        return data

    cur = data.copy()
    weight = 1.0                       # i = 0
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


def _nmf_reconstruct(data, n_components, random_state):
    """Non‑negative matrix factorisation reconstruction (dense input)."""
    # Using ‘nndsvda’ init gives a good deterministic start.
    model = NMF(
        n_components=n_components,
        init="nndsvda",
        solver="cd",
        max_iter=300,
        random_state=random_state,
        alpha=0.0,
        l1_ratio=0.0,
    )
    W = model.fit_transform(data)
    H = model.components_
    return np.dot(W, H)


def _genewise_median_rescale(data, reference, clip=2.0, eps=1e-12):
    """
    Rescale each gene by the median of (data / reference) over cells where the
    reference is non‑zero.  This corrects systematic gene‑wise bias introduced
    by diffusion (or by the extra NMF step).
    """
    mask = reference > eps
    ratio = np.full_like(data, np.nan, dtype=np.float64)
    ratio[mask] = data[mask] / reference[mask]

    median_factors = np.nanmedian(ratio, axis=0)
    median_factors = np.where(np.isnan(median_factors), 1.0, median_factors)
    median_factors = np.clip(median_factors, 1.0 / clip, clip)

    return data * median_factors


def _clip_extreme_values(data, lower_quantile=0.001, upper_quantile=0.999):
    """Clip per‑gene outliers to the 0.1 %–99.9 % range."""
    low = np.quantile(data, lower_quantile, axis=0)
    high = np.quantile(data, upper_quantile, axis=0)

    return np.clip(data, low, high)


def _gene_variance_scaling(data, eps=1e-12):
    """
    Return a variance‑scaled version of ``data``  (X / std) and the scaling
    factors (std per gene).  Scaling improves the geometry of the neighbourhood
    graph without altering the underlying expression information.
    """
    gene_std = np.std(data, axis=0, ddof=0) + eps
    scaled = data / gene_std
    return scaled, gene_std


def _inverse_sqrt_transform(norm_data, libsize_sqrt, eps=1e-12):
    """
    Convert from library‑size‑normalised √‑space back to (approximately)
    raw counts.
    Steps:
        1. undo library‑size normalisation  →  √(counts + 0.5)
        2. square
        3. subtract the Anscombe offset (0.5)
        4. clip at zero.
    """
    # 1. Undo library normalisation
    tmp = norm_data * libsize_sqrt[:, None]

    # 2. Square and 3. subtract offset
    counts_est = np.square(tmp) - 0.5

    # 4. Numerical safety
    np.maximum(counts_est, 0.0, out=counts_est)
    return counts_est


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
    diff_weight_decay=0.3,
    # Gene‑wise variance scaling *before* graph construction
    var_scaling=True,
    # Low‑rank regularisation
    use_svd=True,
    svd_weight=0.4,
    svd_components=None,
    use_nmf=False,
    nmf_weight=0.25,
    nmf_components=None,
    # Gene‑wise rescaling
    gene_rescale=True,
    gene_rescale_clip=2.0,
    # Column / row scaling back to raw totals
    scale_columns=True,
    column_scale_clip=2.0,
    scale_rows=True,
    row_scale_clip=1.5,
    # Small‑value shrinkage (Poisson‑friendly)
    beta_shrink=0.015,
    shrink_thresh=0.3,
    # Tiny blend of the original normalised signal (helps MSE)
    blend_alpha=0.03,
    # Optional clipping of extreme outliers (reduces MSE spikes)
    clip_extremes=False,
    # Verbosity
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a diffusion‑based pipeline
    that respects the “reverse‑normalisation” order needed for a low Poisson
    loss while adding several regularisation tricks that improve log‑space MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes for graph construction.
        Default: ``min(6000, int(0.30 * n_genes))`` (capped at 30 % of genes).

    hvg_method : {"disp", "var"}
        Strategy for HVG selection (dispersion‑based default).

    diff_weight_decay : float (default 0.3)
        Exponential decay factor for weighting diffusion steps (smaller → more
        weight on later steps → stronger smoothing).

    var_scaling : bool
        If True, scale each gene by its standard deviation before building the
        neighbourhood graph (improves graph quality).

    use_svd, svd_weight, svd_components
        Low‑rank truncated‑SVD reconstruction and blending weight.

    use_nmf, nmf_weight, nmf_components
        Optional non‑negative matrix factorisation reconstruction and blending
        weight (adds a second low‑rank regulariser that respects count‑positivity).

    gene_rescale, gene_rescale_clip
        Median‑ratio gene‑wise rescaling after all low‑rank steps.

    scale_columns, column_scale_clip
        Rescale each gene to its original column sum (clip bounds).

    scale_rows, row_scale_clip
        Rescale each cell to its original library size (clip bounds).

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values
        (helps Poisson NLL).

    blend_alpha : float ∈ [0,1]
        Tiny mixture of the original normalised signal (in the √‑space).  A
        small positive value anchors the denoised matrix to the raw data and
        typically lowers MSE.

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

    # Convert to dense float array – diffusion needs a dense matrix,
    # but we keep the graph construction sparse.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))          # ≈1.5 % of cells
    if t is None:
        t = 5                                         # a bit more diffusion
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(6000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)
    nmf_weight = np.clip(float(nmf_weight), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay, "diff_weight_decay:", diff_weight_decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd:", use_svd, "svd_weight:", svd_weight,
              "nmf:", use_nmf, "nmf_weight:", nmf_weight,
              "blend_alpha:", blend_alpha)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # ------------------------------------------------------------------
    # After this step each cell sums to 1 (in the sqrt‑space).
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        target_sum=1.0,
        return_library_size=True,
    )

    # ------------------------------------------------------------------
    # 4️⃣  Optional per‑gene variance scaling (improves graph geometry)
    # ------------------------------------------------------------------
    if var_scaling:
        X_norm_scaled, gene_std = _gene_variance_scaling(X_norm)
    else:
        X_norm_scaled = X_norm
        gene_std = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 5️⃣  HVG selection (graph building only)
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

    # ------------------------------------------------------------------
    # 6️⃣  Build the cell‑cell graph (graphtools)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm_scaled[:, hvgs],
        n_pca=n_pca if X_norm_scaled[:, hvgs].shape[1] > n_pca else None,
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
    # 7️⃣  Diffuse the (variance‑scaled) data with weighted averaging
    # ------------------------------------------------------------------
    data_scaled = _diffuse_weighted_average_including_self(
        X_norm_scaled,
        diff_op,
        n_iter=t,
        weight_decay=diff_weight_decay,
    )
    # Undo variance scaling
    data = data_scaled * gene_std

    # ------------------------------------------------------------------
    # 8️⃣  Tiny blend of the original normalised signal (helps MSE)
    # ------------------------------------------------------------------
    if blend_alpha > 0.0:
        data = (1.0 - blend_alpha) * data + blend_alpha * X_norm

    # ------------------------------------------------------------------
    # 9️⃣  Low‑rank SVD reconstruction + blending (optional)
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
    # 🔟  Optional NMF low‑rank reconstruction + blending
    # ------------------------------------------------------------------
    if use_nmf and nmf_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if nmf_components is None or nmf_components <= 0:
            nmf_components = max(20, int(0.05 * max_components))
        nmf_components = int(np.clip(nmf_components, 1, max_components))

        if verbose:
            print("[magic_denoise] NMF reconstruction –", nmf_components,
                  "components (weight:", nmf_weight, ")")

        nmf_recon = _nmf_reconstruct(data, nmf_components, rnd)
        data = (1.0 - nmf_weight) * data + nmf_weight * nmf_recon

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Gene‑wise median rescaling (helps log‑space MSE)
    # ------------------------------------------------------------------
    if gene_rescale:
        data = _genewise_median_rescale(
            data,
            X_norm,
            clip=gene_rescale_clip,
        )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Inverse sqrt transform (correct order) + restore per‑cell scaling
    # ------------------------------------------------------------------
    data = _inverse_sqrt_transform(data, libsize_sqrt)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Gene‑wise column scaling to match original totals (optional)
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Row‑wise scaling to recover original library sizes (optional)
    # ------------------------------------------------------------------
    if scale_rows:
        data = _scale_rows_to_raw(data, X_arr, clip=row_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣7️⃣  Optional clipping of extreme outliers (reduces MSE spikes)
    # ------------------------------------------------------------------
    if clip_extremes:
        data = _clip_extreme_values(
            data,
            lower_quantile=0.001,
            upper_quantile=0.999,
        )

    # ------------------------------------------------------------------
    # 1️⃣8️⃣  Final safety clamp
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return the denoised count matrix (same shape as input)
    # ------------------------------------------------------------------
    return data
