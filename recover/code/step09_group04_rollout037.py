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
#  applying a set of extra regularisation tricks that improve log‑space
#  MSE.
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD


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


def _diffuse_weighted_average(data, diff_op, n_iter: int,
                              weight_decay: float = 0.35):
    """
    Weighted average of diffusion steps.
    w_i = exp(-weight_decay * i)  (i = 0, …, n_iter)
    """
    if n_iter <= 0:
        return data

    # pre‑compute weights (including i = 0)
    steps = np.arange(n_iter + 1)
    weights = np.exp(-weight_decay * steps)
    weights[0] = 1.0          # force exact self‑step weight

    cur = data.copy()
    acc = cur * weights[0]
    sum_weights = weights[0]

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        acc += cur * weights[i]
        sum_weights += weights[i]

    return acc / sum_weights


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
    """Median‑ratio gene‑wise rescaling to undo diffusion bias."""
    mask = reference > eps
    ratio = np.full_like(data, np.nan, dtype=np.float64)
    ratio[mask] = data[mask] / reference[mask]

    median_factors = np.nanmedian(ratio, axis=0)
    median_factors = np.where(np.isnan(median_factors), 1.0, median_factors)
    median_factors = np.clip(median_factors, 1.0 / clip, clip)

    return data * median_factors


def _scale_columns_to_raw(data, raw_counts, clip=1.8, eps=1e-12):
    """Rescale each gene to match its original column sum."""
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)
    return data * scale_factors


def _scale_rows_to_raw(data, raw_counts, clip=1.4, eps=1e-12):
    """Rescale each cell to reproduce its original library size."""
    raw_row_sum = np.asarray(raw_counts.sum(axis=1)).ravel()
    den_row_sum = np.asarray(data.sum(axis=1)).ravel()

    scale_factors = raw_row_sum / (den_row_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)
    return data * scale_factors[:, None]


def _shrink_small_nonobserved(data, raw_counts, beta, thresh=0.5):
    """
    Compress values that are (a) >0, (b) below `thresh`, and (c) were not
    observed in the raw matrix.  The map f(x)=x²/(x+β) is smooth,
    pushes tiny dropout‑imputed values toward zero and improves Poisson NLL.
    """
    out = np.array(data, copy=False)
    mask = (raw_counts == 0) & (out > 0) & (out < thresh)

    x = out[mask]
    out[mask] = (x * x) / (x + beta)

    return out


def _clip_extreme_values(data, lower_quantile=0.001, upper_quantile=0.999):
    """Clip per‑gene outliers to the 0.1 %–99.9 % range."""
    low = np.quantile(data, lower_quantile, axis=0)
    high = np.quantile(data, upper_quantile, axis=0)
    return np.clip(data, low, high)


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # Graph / diffusion hyper‑parameters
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
    svd_weight=0.30,
    svd_components=None,
    # Gene‑wise rescaling
    gene_rescale=True,
    gene_rescale_clip=2.0,
    # Column / row scaling back to raw totals
    scale_columns=True,
    column_scale_clip=1.8,
    scale_rows=True,
    row_scale_clip=1.4,
    # Small‑value shrinkage (Poisson‑friendly)
    beta_shrink=0.05,
    shrink_thresh=0.5,
    # Blend of raw normalised signal (helps MSE)
    blend_alpha=0.08,
    # Optional clipping of extreme outliers
    clip_extremes=True,
    # Verbosity
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline.  The algorithm follows the “reverse‑normalisation”
    order that is essential for a low Poisson loss while adding a collection
    of regularisation tricks that lower the log‑space MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        Default: ``min(6000, int(0.30 * n_genes))``.

    hvg_method : {"disp", "var"}
        HVG selection strategy (dispersion‑based by default).

    diff_weight_decay : float, default 0.35
        Exponential decay for weighting diffusion steps.  Smaller values give
        more weight to later steps (stronger smoothing).

    use_svd, svd_weight, svd_components
        Low‑rank reconstruction. ``svd_weight`` blends the diffusion result
        with the SVD approximation.

    gene_rescale, gene_rescale_clip
        Median‑ratio gene‑wise rescaling after diffusion.

    scale_columns, column_scale_clip
        Rescale each gene to the original column sum (optional).

    scale_rows, row_scale_clip
        Rescale each cell to the original library size (optional).

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small, **unobserved**
        values – a key factor for Poisson‑friendly denoising.

    blend_alpha : float ∈ [0,1]
        Tiny mixture of the original library‑size‑normalised signal (in the
        square‑root space).  A small positive value anchors the denoised matrix
        to the raw data and typically reduces MSE.

    clip_extremes : bool
        If True, extreme per‑gene outliers are clipped to the 0.1 %–99.9 %
        range after all other corrections.

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative denoised count matrix, ready for downstream evaluation.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Validation & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float matrix (diffusion needs a dense representation)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters tuned for PBMC
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.02 * n_cells))           # ~2 % of cells
    if t is None:
        t = 5                                         # default diffusion steps
    if decay is None:
        decay = 0.5                                   # kernel decay
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(6000, int(0.30 * n_genes))        # up to 30 % of genes
    if n_pca is None:
        n_pca = min(80, n_hvg)                        # PCA dimensionality

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay, "diff_weight_decay:", diff_weight_decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd_weight:", svd_weight, "blend_alpha:", blend_alpha)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection (graph building only)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # fallback – variance based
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
    data = _diffuse_weighted_average(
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
            # 7 % of the smaller dimension, but at least 30 components
            svd_components = max(30, int(0.07 * max_components))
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
    data = np.square(data)               # (√‑space)^2 ≈ counts + 0.5
    data = data * libsize_sqrt[:, None]  # undo per‑cell normalisation

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Column‑wise scaling to match original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Row‑wise scaling to recover original library sizes
    # ------------------------------------------------------------------
    if scale_rows:
        data = _scale_rows_to_raw(data, X_arr, clip=row_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of tiny, *unobserved* values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_nonobserved(
            data, X_arr, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Optional clipping of extreme per‑gene outliers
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
    # 🏁  Return dense denoised matrix
    # ------------------------------------------------------------------
    return data
