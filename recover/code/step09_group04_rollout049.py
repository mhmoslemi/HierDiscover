# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v4)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  Description
#  -----------
#  An enhanced diffusion‑based imputation pipeline that respects the
#  “reverse‑normalisation” order required for low Poisson loss while
#  adding several regularisation tricks that lower log‑space MSE.
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD


# ----------------------------------------------------------------------
#  Helper functions (all top‑level)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like HVG selection based on mean‑dispersion."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    dispersion = gene_vars / (gene_means + eps)

    # Bin by mean expression and Z‑score dispersion within each bin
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
    steps.  Weights follow an exponential decay: w_i = exp(-weight_decay*i).
    The self‑step (i=0) always has weight 1.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    weight = 1.0          # i = 0
    acc = cur * weight
    sum_weights = weight

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        weight = np.exp(-weight_decay * i)
        acc += cur * weight
        sum_weights += weight

    return acc / sum_weights


def _shrink_small_values_conditional(X, beta, thresh=0.4):
    """
    Smoothly compress values 0 < x < thresh using:
        f(x) = x² / (x + β)
    This reduces tiny imputed counts (good for Poisson) while staying
    differentiable.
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
    reference is non‑zero.  Corrects systematic gene‑wise bias introduced by
    diffusion.
    """
    mask = reference > eps
    ratio = np.full_like(data, np.nan, dtype=np.float64)
    ratio[mask] = data[mask] / reference[mask]

    median_factors = np.nanmedian(ratio, axis=0)
    median_factors = np.where(np.isnan(median_factors), 1.0, median_factors)
    median_factors = np.clip(median_factors, 1.0 / clip, clip)

    return data * median_factors


def _clip_extreme_values(data, lower_quantile=0.001, upper_quantile=0.999):
    """Clip per‑gene extreme outliers."""
    low = np.quantile(data, lower_quantile, axis=0)
    high = np.quantile(data, upper_quantile, axis=0)
    return np.clip(data, low, high)


def _balance_matrix_iterative(data,
                              target_row_sum,
                              target_col_sum,
                              max_iter=3,
                              row_clip=1.5,
                              col_clip=2.0,
                              eps=1e-12):
    """
    Alternating row‑/column‑scaling (Sinkhorn‑style) to jointly match the
    original library‑size and gene‑wise totals.  A few iterations are enough
    for convergence on typical scRNA‑seq matrices.
    """
    data = np.asarray(data, dtype=np.float64, copy=False)
    for i in range(max_iter):
        # Row scaling
        cur_row = np.maximum(data.sum(axis=1), eps)
        row_factor = target_row_sum / cur_row
        row_factor = np.clip(row_factor, 1.0 / row_clip, row_clip)
        data *= row_factor[:, None]

        # Column scaling
        cur_col = np.maximum(data.sum(axis=0), eps)
        col_factor = target_col_sum / cur_col
        col_factor = np.clip(col_factor, 1.0 / col_clip, col_clip)
        data *= col_factor

    return data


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
    hvg_method="disp",
    # Diffusion weighting
    diff_weight_decay=0.35,
    # Low‑rank regularisation
    use_svd=True,
    svd_weight=0.85,
    svd_components=None,
    # Gene‑wise rescaling
    gene_rescale=True,
    gene_rescale_clip=2.0,
    # Iterative balancing (instead of simple column/row scaling)
    balance_iter=3,
    row_scale_clip=1.5,
    column_scale_clip=2.0,
    # Small‑value shrinkage (Poisson‑friendly)
    beta_shrink=0.05,
    shrink_thresh=0.4,
    zero_cut=0.15,
    # Tiny blend of raw normalised signal (helps MSE)
    blend_alpha=0.04,
    # Optional clipping of extreme outliers
    clip_extremes=False,
    # Verbosity
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced diffusion‑based
    pipeline.  The routine respects the “reverse‑normalisation” order that
    yields low Poisson loss while adding several regularisation tricks that
    improve log‑space MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes for graph construction.  Default:
        ``min(6000, int(0.30 * n_genes))``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection (dispersion‑based by default).

    diff_weight_decay : float
        Exponential decay for weighting diffusion steps (smaller → more weight
        on later steps).

    use_svd, svd_weight, svd_components
        Low‑rank reconstruction. ``svd_weight`` blends diffusion and the SVD
        approximation.

    gene_rescale, gene_rescale_clip
        Median‑ratio gene‑wise rescaling after diffusion.

    balance_iter, row_scale_clip, column_scale_clip
        Iterative row/column balancing to jointly match original library‑size
        and gene totals.

    beta_shrink, shrink_thresh, zero_cut
        Aggressive shrinkage of tiny values (helps Poisson loss) and a hard
        zero‑cut.

    blend_alpha : float ∈ [0,1]
        Tiny mixture of the original normalised signal (in sqrt‑space).  A
        small positive value anchors the result to the raw data and usually
        lowers MSE.

    clip_extremes : bool
        If True, per‑gene extreme outliers are clipped to the 0.1 %–99.9 %
        range after all other processing.

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Validation & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to *dense* float array – required for the diffusion step.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))   # ≈1.5 % of cells
    if t is None:
        t = 4                                 # number of diffusion steps
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(6000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay, "diff_weight_decay:", diff_weight_decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd:", use_svd, "svd_weight:", svd_weight, "blend_alpha:", blend_alpha)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in sqrt‑space* (row sums → 1)
    # ------------------------------------------------------------------
    libsize_sqrt = np.maximum(X_sqrt.sum(axis=1), 1e-12)    # shape (n_cells,)
    X_norm = X_sqrt / libsize_sqrt[:, None]                # each cell sums to 1

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection (graph only)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # fallback variance‑based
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
            svd_components = max(30, int(0.08 * max_components))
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
    data = np.square(data)                # (√‑space)² ≈ counts + 0.5
    data = data * libsize_sqrt[:, None]   # undo per‑cell normalisation

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Iterative row/column balancing to match original totals
    # ------------------------------------------------------------------
    target_row_sum = np.asarray(X_arr.sum(axis=1)).ravel()
    target_col_sum = np.asarray(X_arr.sum(axis=0)).ravel()

    if balance_iter > 0:
        data = _balance_matrix_iterative(
            data,
            target_row_sum,
            target_col_sum,
            max_iter=balance_iter,
            row_clip=row_scale_clip,
            col_clip=column_scale_clip,
        )
    else:
        # Fallback to single‑pass scaling (kept for backward compatibility)
        # Column scaling
        raw_gene_sum = target_col_sum
        den_gene_sum = np.asarray(data.sum(axis=0)).ravel()
        col_factor = raw_gene_sum / (den_gene_sum + 1e-12)
        col_factor = np.clip(col_factor, 1.0 / column_scale_clip, column_scale_clip)
        data *= col_factor

        # Row scaling
        raw_cell_sum = target_row_sum
        den_cell_sum = np.asarray(data.sum(axis=1)).ravel()
        row_factor = raw_cell_sum / (den_cell_sum + 1e-12)
        row_factor = np.clip(row_factor, 1.0 / row_scale_clip, row_scale_clip)
        data = data * row_factor[:, None]

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Shrink very small values (Poisson‑friendly) + hard zero cut
    # ------------------------------------------------------------------
    data = _shrink_small_values_conditional(
        data, beta=beta_shrink, thresh=shrink_thresh
    )
    # Push near‑zero predictions to exact zero – beneficial for Poisson NLL
    zero_mask = (data > 0) & (data < zero_cut)
    data[zero_mask] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Optional clipping of extreme outliers (reduces occasional MSE spikes)
    # ------------------------------------------------------------------
    if clip_extremes:
        data = _clip_extreme_values(data, lower_quantile=0.001, upper_quantile=0.999)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Final safety clamp
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return the denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return data
