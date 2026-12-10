# =============================================================================
#  Improved MAGIC‑style denoiser (v5)
#  – added gene‑wise diffusion
#  – deeper cell diffusion, stronger blend with raw signal
#  – tighter low‑rank & median‑rescaling
#  – more aggressive tiny‑value shrinkage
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
#  Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑style HVG selection based on mean‑dispersion."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    dispersion = gene_vars / (gene_means + eps)

    # Bin by mean expression and z‑score the dispersion in every bin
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
    weight = 1.0
    acc = cur * weight
    sum_weights = weight

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        weight = np.exp(-weight_decay * i)
        acc += cur * weight
        sum_weights += weight

    return acc / sum_weights


def _diffuse_weighted_average_including_self_columns(data, diff_op, n_iter: int,
                                                    weight_decay: float = 0.35):
    """
    Same as ``_diffuse_weighted_average_including_self`` but diffuses **across
    columns** (genes).  ``data`` shape is (n_cells, n_genes) and ``diff_op`` is a
    (n_genes, n_genes) row‑stochastic diffusion operator.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    weight = 1.0
    acc = cur * weight
    sum_weights = weight

    for i in range(1, n_iter + 1):
        cur = cur.dot(diff_op)          # diffusion across genes
        weight = np.exp(-weight_decay * i)
        acc += cur * weight
        sum_weights += weight

    return acc / sum_weights


def _shrink_small_values_conditional(X, beta, thresh=0.5):
    """
    Compress values 0 < x < thresh using a smooth concave map:
        f(x) = x² / (x + β)
    This pushes tiny imputed counts toward zero (helps Poisson‑NLL) while
    remaining smooth.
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
    Clip per‑gene outliers: values below the lower quantile are raised to that
    value; values above the upper quantile are capped.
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
    # Cell diffusion weighting
    diff_weight_decay=0.35,
    # Gene‑wise diffusion (new)
    gene_diffusion=True,
    t_gene=2,
    knn_gene=None,
    gene_diff_weight_decay=0.30,
    # Low‑rank SVD regularisation
    use_svd=True,
    svd_weight=0.45,
    svd_components=None,
    # Gene‑wise median rescaling
    gene_rescale=True,
    gene_rescale_clip=1.5,
    # Matrix‑balancing (row/col scaling)
    column_scale_clip=1.4,
    row_scale_clip=1.2,
    # Small‑value shrinkage (Poisson‑friendly)
    beta_shrink=0.03,
    shrink_thresh=0.5,
    # Tiny blend of raw normalised signal (helps MSE)
    blend_alpha=0.04,
    # Optional clipping of extreme outliers
    clip_extremes=False,
    # Verbosity
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style diffusion
    pipeline.  The novel element is an optional diffusion step in gene‑space,
    which further smooths expression across co‑expressed genes while the rest of
    the procedure (cell diffusion, low‑rank SVD, marginal balancing, tiny‑value
    shrinkage) closely follows the well‑tested v4 implementation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes (default ≈30 % of genes, capped at 3000).

    hvg_method : {"disp", "var"}
        HVG selection strategy (default dispersion‑based).

    diff_weight_decay : float, default 0.35
        Exponential decay for weighting successive diffusion steps.

    gene_diffusion : bool, default True
        If True, perform an additional diffusion across the gene dimension on
        the HVG subset.

    t_gene, knn_gene, gene_diff_weight_decay
        Hyper‑parameters for the gene‑wise diffusion (see above).

    use_svd, svd_weight, svd_components
        Low‑rank SVD regularisation.  ``svd_weight`` controls the blend between
        diffusion and SVD reconstruction.

    gene_rescale, gene_rescale_clip
        Whether to perform gene‑wise median‑ratio rescaling after diffusion.

    column_scale_clip, row_scale_clip
        Clipping bounds for the row/column balancing scaling factors.

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values (improves
        Poisson‑NLL).

    blend_alpha : float ∈ [0, 1]
        Small mixture of the original normalised signal that anchors the
        solution (helps MSE).

    clip_extremes : bool
        If True, clip per‑gene outliers to the 0.1 %–99.9 % range.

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

    # Convert to dense float64 – required for the sqrt‑transform and most
    # downstream ops.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.02 * n_cells))          # ≈2 % of cells
    if t is None:
        t = 4                                         # deeper diffusion
    if decay is None:
        decay = 0.5                                   # kernel decay
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.30 * n_genes))        # up to 30 % of genes
    if n_pca is None:
        n_pca = min(100, n_hvg)                       # richer PCA space

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)

    if gene_diffusion and knn_gene is None:
        knn_gene = max(10, int(0.01 * n_hvg))

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] params → knn:", knn,
              "t:", t, "decay:", decay,
              "diff_weight_decay:", diff_weight_decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd:", use_svd, "svd_weight:", svd_weight,
              "gene_diffusion:", gene_diffusion)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space* (each cell → sum 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection (graph construction only)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # variance‑based fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] selected HVGs:", hvgs.size)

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
    # 6️⃣  Diffuse the *full* normalised data with weighted averaging (cell‑wise)
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average_including_self(
        X_norm, diff_op, n_iter=t, weight_decay=diff_weight_decay
    )

    # ------------------------------------------------------------------
    # 7️⃣  Small blend of the original normalised signal (helps MSE)
    # ------------------------------------------------------------------
    if blend_alpha > 0.0:
        data = (1.0 - blend_alpha) * data + blend_alpha * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Low‑rank SVD reconstruction + blending (optional)
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(30, int(0.10 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components (weight:", svd_weight, ")")

        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 9️⃣  OPTIONAL gene‑wise diffusion on the HVG subset
    # ------------------------------------------------------------------
    if gene_diffusion:
        # Build a gene‑gene graph on the transposed HVG matrix
        data_hvg = data[:, hvgs]                     # (cells, hvgs)

        # PCA for gene graph – keep it low‑dimensional
        n_pca_gene = min(30, hvgs.size // 2)

        gene_graph = graphtools.Graph(
            data_hvg.T,                               # genes as rows
            n_pca=n_pca_gene if hvgs.size > n_pca_gene else None,
            knn=knn_gene,
            knn_max=knn_gene * 3,
            decay=0.5,
            thresh=1e-4,
            random_state=rnd,
            n_jobs=n_jobs,
            verbose=0,
        )
        gene_diff_op = gene_graph.diff_op  # (hvgs, hvgs)

        data_hvg = _diffuse_weighted_average_including_self_columns(
            data_hvg, gene_diff_op, n_iter=t_gene,
            weight_decay=gene_diff_weight_decay
        )
        # Write the smoothed HVG block back into the full matrix
        data[:, hvgs] = data_hvg

    # ------------------------------------------------------------------
    # 🔟  Gene‑wise median rescaling (helps log‑space MSE)
    # ------------------------------------------------------------------
    if gene_rescale:
        data = _genewise_median_rescale(
            data, X_norm, clip=gene_rescale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                         # (√‑space)² ≈ counts + 0.5
    data = data * libsize_sqrt[:, None]            # undo per‑cell normalisation

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Joint row‑/column balancing to recover original library sizes
    # ------------------------------------------------------------------
    raw_row_sum = np.asarray(X_arr.sum(axis=1)).ravel()
    raw_col_sum = np.asarray(X_arr.sum(axis=0)).ravel()

    data = _balance_to_marginals(
        data,
        target_row=raw_row_sum,
        target_col=raw_col_sum,
        row_clip=row_scale_clip,
        col_clip=column_scale_clip,
        max_iter=5,
    )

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
