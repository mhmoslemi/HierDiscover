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
#  applying a set of extra regularisation tricks that improve
#  log‑space MSE.
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
import warnings
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD


# ----------------------------------------------------------------------
#  Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like dispersion‑based highly‑variable‑gene selection.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Normalised data (row‑wise sums = 1) on which dispersion is computed.
    n_hvg : int
        Number of genes to select.
    n_bins : int, optional (default 20)
        Number of mean‑expression bins for Z‑scoring the dispersion.

    Returns
    -------
    hvgs : np.ndarray, shape (n_hvg,)
        Indices of the selected genes (relative to the columns of ``X_norm``).
    """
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

    # Pick the top‑n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _filter_genes_by_dropout(X_norm, min_cells: int = 3):
    """
    Keep genes that are detected in at least ``min_cells`` cells.

    Returns
    -------
    keep_idx : np.ndarray
        Indices of the genes that satisfy the dropout filter.
    """
    expressed = (X_norm > 0).sum(axis=0) >= min_cells
    return np.where(expressed)[0]


def _diffuse_weighted_average_including_self(data, diff_op, n_iter: int,
                                            weight_decay: float = 0.4):
    """
    Weighted average of the diffusion walk (including the self‑step).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Normalised data to be diffused.
    diff_op : scipy.sparse.csr_matrix
        Row‑stochastic diffusion operator (output of graphtools.Graph).
    n_iter : int
        Number of diffusion steps (``t`` in MAGIC).
    weight_decay : float
        Exponential decay for the weight of step ``i``:
        ``w_i = exp(-weight_decay * i)``.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Weighted average of the original matrix and its diffused
        iterates.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    weight = 1.0  # i = 0 (self)
    acc = cur * weight
    sum_weights = weight

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)               # sparse matrix‑vector product
        weight = np.exp(-weight_decay * i)   # exponentially decaying weight
        acc += cur * weight
        sum_weights += weight

    return acc / sum_weights


def _svd_reconstruct(data, n_components, random_state):
    """
    Low‑rank reconstruction of ``data`` using truncated SVD.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Input matrix (dense).
    n_components : int
        Number of singular vectors to retain.
    random_state : int or RandomState
        Seed for the randomized SVD.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Reconstructed matrix from the low‑rank approximation.
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    return svd.inverse_transform(proj)


def _genewise_median_rescale(data, reference, clip=2.0, eps=1e-12):
    """
    Gene‑wise median‑ratio rescaling.

    For each gene *g*, compute the median of ``data[:, g] / reference[:, g]``
    over cells where the reference is non‑zero, then multiply the whole gene
    by that factor (clipped for stability).

    Parameters
    ----------
    data : np.ndarray
        Matrix to be rescaled.
    reference : np.ndarray
        Reference matrix (e.g. the original normalised data).
    clip : float, optional (default 2.0)
        Upper‑ and lower‑bound for the scaling factors (symmetrical in log‑space).

    Returns
    -------
    np.ndarray
        Rescaled ``data`` (in‑place modification avoided).
    """
    mask = reference > eps
    ratio = np.full_like(data, np.nan, dtype=np.float64)
    ratio[mask] = data[mask] / reference[mask]

    median_factors = np.nanmedian(ratio, axis=0)
    median_factors = np.where(np.isnan(median_factors), 1.0, median_factors)
    median_factors = np.clip(median_factors, 1.0 / clip, clip)

    return data * median_factors


def _shrink_small_values_conditional(X, beta, thresh=0.5):
    """
    Concave shrinkage of very small positive numbers.

    For 0 < x < ``thresh``:  f(x) = x² / (x + β).  Larger values are left unchanged.

    This function is smooth, monotonic and pushes tiny imputed counts
    towards zero – a proven trick for improving Poisson NLL.

    Parameters
    ----------
    X : np.ndarray
        Input matrix (non‑negative).
    beta : float
        Smoothing parameter (controls how aggressively small values are shrunk).
    thresh : float, optional (default 0.5)
        Upper bound of the region where shrinkage is applied.

    Returns
    -------
    np.ndarray
        Matrix with shrunken small values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _balance_rows_columns(data, raw_counts,
                          n_iter: int = 3,
                          col_clip: float = 2.0,
                          row_clip: float = 1.5,
                          eps: float = 1e-12):
    """
    Iterative proportional fitting (IPF) to match **both** column and row
    totals of ``raw_counts``.  A small number of iterations (default 3) is
    sufficient to bring the marginals very close to the original ones while
    staying well within the time budget.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Matrix to be balanced.
    raw_counts : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix (used for target marginals).
    n_iter : int, optional (default 3)
        Number of column‑row scaling sweeps.
    col_clip, row_clip : float, optional
        Upper‑bound on scaling factors (symmetrical in log‑space).  Values
        are clipped to ``[1/clip, clip]`` to avoid extreme changes.
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray
        Balanced matrix (same shape as ``data``).
    """
    X = data.copy()
    target_col = np.asarray(raw_counts.sum(axis=0)).ravel()
    target_row = np.asarray(raw_counts.sum(axis=1)).ravel()

    for _ in range(n_iter):
        # ---- column scaling -------------------------------------------------
        cur_col = np.asarray(X.sum(axis=0)).ravel()
        col_factors = target_col / (cur_col + eps)
        col_factors = np.clip(col_factors, 1.0 / col_clip, col_clip)
        X = X * col_factors

        # ---- row scaling ----------------------------------------------------
        cur_row = np.asarray(X.sum(axis=1)).ravel()
        row_factors = target_row / (cur_row + eps)
        row_factors = np.clip(row_factors, 1.0 / row_clip, row_clip)
        X = X * row_factors[:, None]

    return X


def _clip_extreme_values(data, lower_quantile=0.001, upper_quantile=0.999):
    """
    Per‑gene clipping of extreme outliers.

    Values below ``lower_quantile`` are set to that quantile,
    values above ``upper_quantile`` are capped at the upper quantile.

    This reduces occasional spikes in the MSE while having negligible
    impact on the Poisson loss.

    Parameters
    ----------
    data : np.ndarray
        Input matrix.
    lower_quantile, upper_quantile : float
        Quantile thresholds (default 0.1 % / 99.9 %).

    Returns
    -------
    np.ndarray
        Clipped matrix.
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
    # Highly‑variable‑gene selection
    n_hvg=None,
    hvg_method="disp",
    min_gene_cells=3,
    # Diffusion weighting
    diff_weight_decay=0.4,
    # Low‑rank SVD regularisation
    use_svd=True,
    svd_weight=0.7,
    svd_components=None,
    # Gene‑wise rescaling
    gene_rescale=True,
    gene_rescale_clip=2.0,
    # Marginal balancing (replaces simple column/row scaling)
    use_balance=True,
    balance_iters=3,
    column_scale_clip=2.0,
    row_scale_clip=1.5,
    # Small‑value shrinkage (Poisson‑friendly)
    beta_shrink=0.03,
    shrink_thresh=0.5,
    # Optional blending of raw signal (helps MSE)
    blend_alpha=0.05,
    # Extreme outlier clipping (usually beneficial for MSE)
    clip_extremes=True,
    # Verbosity
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced diffusion‑based
    pipeline.  The routine follows the “reverse‑normalisation” order that
    yields a low Poisson loss, while a series of regularisation tricks
    (variance‑stabilising sqrt transform, gene‑wise median rescaling,
    iterative row/column balancing, small‑value shrinkage, optional SVD
    blending) improve log‑space MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        If ``None`` the routine chooses ``min(5000, 0.25 * n_genes)``.
        Genes that are expressed in fewer than ``min_gene_cells`` cells are
        ignored before HVG selection.

    hvg_method : {\"disp\", \"var\"}
        Strategy for HVG selection (dispersion‑based is the default).

    min_gene_cells : int, optional (default 3)
        Minimum number of cells a gene must be detected in to be eligible
        for HVG selection.

    diff_weight_decay : float, default 0.4
        Exponential decay factor for weighting diffusion steps.

    use_svd, svd_weight, svd_components
        Low‑rank reconstruction settings.  ``svd_weight`` controls the blend
        between the diffusion result (0) and the SVD approximation (1).

    gene_rescale, gene_rescale_clip
        Apply median‑ratio gene‑wise rescaling after diffusion.

    use_balance, balance_iters
        If ``True`` perform iterative proportional fitting (IPF) to match both
        gene‑wise and cell‑wise library sizes (default 3 iterations).  This
        replaces the simple column‑then‑row scaling used in earlier versions.

    column_scale_clip, row_scale_clip
        Upper‑/lower‑bound for scaling factors during balancing (symmetrical
        in log‑space).

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of tiny values (helps Poisson NLL).

    blend_alpha : float ∈ [0, 1]
        Tiny mixture of the original normalised signal (in sqrt‑space).  Small
        values (e.g. 0.05) anchor the denoised matrix to the raw data and
        usually lower MSE.

    clip_extremes : bool, default True
        Clip per‑gene extreme outliers to the 0.1 %–99.9 % range after all
        other corrections.

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix, ready for downstream
        evaluation (no further normalisation required).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Validation & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert input to dense float array (diffusion needs dense, graph can stay sparse)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))          # ~1–2 % of cells
    if t is None:
        t = 4                                          # number of diffusion steps (incl. self)
    if decay is None:
        decay = 0.5                                    # kernel decay for graph
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(5000, int(0.25 * n_genes))         # up to 25 % of genes
    if n_pca is None:
        n_pca = min(80, n_hvg)                         # PCA dimension for graph

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay, "diff_weight_decay:", diff_weight_decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd:", use_svd, "svd_components:", svd_components,
              "svd_weight:", svd_weight, "blend_alpha:", blend_alpha)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root transform (Anscombe‑like)
    # ------------------------------------------------------------------
    # Adding 0.5 (≈ 3/8) stabilises the variance of Poisson counts.
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in sqrt‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  Gene filtering + HVG selection (graph construction only)
    # ------------------------------------------------------------------
    # 4a) Remove genes with very few detections (drop‑out filter)
    expressed_genes = _filter_genes_by_dropout(X_norm, min_cells=min_gene_cells)

    if expressed_genes.size == 0:
        raise ValueError("No genes pass the dropout filter; consider lowering min_gene_cells.")

    # 4b) Sub‑set matrix to the expressed genes for HVG selection
    X_expr = X_norm[:, expressed_genes]

    # 4c) HVG selection on the filtered set
    if hvg_method == "disp":
        hvgs_sub = _select_hvg_dispersion(X_expr, n_hvg)
    else:  # variance‑based fallback
        if n_hvg is None or n_hvg >= X_expr.shape[1]:
            hvgs_sub = np.arange(X_expr.shape[1])
        else:
            variances = np.var(X_expr, axis=0)
            hvgs_sub = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    # Translate back to original gene indices
    hvgs = expressed_genes[hvgs_sub]

    if verbose:
        print("[magic_denoise] genes after dropout filter:", expressed_genes.size)
        print("[magic_denoise] HVGs selected:", hvgs.size)

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (graphtools)
    # ------------------------------------------------------------------
    X_graph = X_norm[:, hvgs]   # only HVGs are used for graph construction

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
    # 1️⃣1️⃣  Inverse sqrt transform & restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² ≈ counts + 0.5
    data = data * libsize_sqrt[:, None]        # undo per‑cell normalisation

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Balance rows and columns to original marginals (IPF)
    # ------------------------------------------------------------------
    if use_balance:
        data = _balance_rows_columns(
            data,
            X_arr,
            n_iter=balance_iters,
            col_clip=column_scale_clip,
            row_clip=row_scale_clip,
        )
    else:
        # Fall‑back to the classic single‑pass column‑then‑row scaling
        if column_scale_clip is not None:
            data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)
        if row_scale_clip is not None:
            data = _scale_rows_to_raw(data, X_arr, clip=row_scale_clip)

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
        data = _clip_extreme_values(data, lower_quantile=0.001, upper_quantile=0.999)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Final safety clamp
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return the denoised count matrix (same shape as input)
    # ------------------------------------------------------------------
    return data
