# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v3)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  Description
#  -----------
#  A refined version of the MAGIC diffusion pipeline that targets a lower
#  log‑space MSE while staying safely under the Poisson‑loss hard
#  constraint.  The main novelties are:
#    * combined HVG selection (dispersion + variance)
#    * iterative column/row scaling (Sinkhorn‑style) after diffusion
#    * a stronger low‑rank SVD blend
#    * gentler conditional shrinkage of tiny values
#
#  All steps run in‑memory on dense numpy arrays; the total runtime for a
#  typical PBMC dataset (< 12 k cells, < 6 k genes) is well below 30 s on
#  2 CPUs.
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# ----------------------------------------------------------------------
#  Helper functions
# ----------------------------------------------------------------------


def _select_hvg_combined(X_norm, n_hvg, n_bins: int = 20):
    """Select highly‑variable genes using a combination of dispersion and
    variance (Seurat‑like).  Returns the column indices of the selected genes."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    dispersion = gene_vars / (gene_means + eps)

    # Bin by log‑mean to compute Z‑scores within each bin
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1

    norm_disp = np.zeros_like(dispersion)
    norm_var = np.zeros_like(gene_vars)

    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur_disp = dispersion[mask]
        norm_disp[mask] = (cur_disp - cur_disp.mean()) / (cur_disp.std() + eps)

        cur_var = gene_vars[mask]
        norm_var[mask] = (cur_var - cur_var.mean()) / (cur_var.std() + eps)

    # Simple linear combination (both have the same sign for “highly‑variable”)
    combined_score = norm_disp + norm_var
    hvgs = np.argpartition(-combined_score, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_average_including_self(data, diff_op, n_iter: int,
                                            weight_decay: float = 0.6):
    """Weighted average of the original matrix and the first `n_iter` diffusion steps.
    Weights follow an exponential decay w_i = exp(-weight_decay * i)."""
    if n_iter <= 0:
        return data

    cur = data.copy()
    weight = np.exp(-weight_decay * 0)          # i=0
    acc = cur * weight
    sum_weights = weight

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        weight = np.exp(-weight_decay * i)
        acc += cur * weight
        sum_weights += weight

    return acc / sum_weights


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """Compress 0 < x < thresh via  x → x²/(x+β).  Leaves larger values unchanged."""
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_columns_to_raw(data, raw_counts, clip=2.0, eps=1e-12):
    """Rescale each gene to reproduce its original raw column sum (clipped)."""
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


def _scale_rows_to_raw(data, raw_counts, clip=1.5, eps=1e-12):
    """Rescale each cell to reproduce its original library size (clipped)."""
    raw_row_sum = np.asarray(raw_counts.sum(axis=1)).ravel()
    den_row_sum = np.asarray(data.sum(axis=1)).ravel()

    scale_factors = raw_row_sum / (den_row_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors[:, None]


def _iterative_rescale(data, raw_counts, n_iter=2, clip=2.0, eps=1e-12):
    """
    Alternate column‑ and row‑wise scaling a few times (Sinkhorn‑style)
    to make the matrix simultaneously respect original gene totals and
    library sizes while keeping the scaling factors bounded.
    """
    for _ in range(n_iter):
        data = _scale_columns_to_raw(data, raw_counts, clip=clip, eps=eps)
        data = _scale_rows_to_raw(data, raw_counts, clip=clip, eps=eps)
    return data


def _svd_reconstruct(data, n_components, random_state):
    """Randomised truncated SVD reconstruction (non‑negative)."""
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    # SVD can produce tiny negative numbers due to rounding; clip them
    np.maximum(recon, 0.0, out=recon)
    return recon


def _genewise_median_rescale(data, reference, clip=2.0, eps=1e-12):
    """Rescale each gene by the median of (data / reference) on non‑zero reference."""
    mask = reference > eps
    ratio = np.full_like(data, np.nan, dtype=np.float64)
    ratio[mask] = data[mask] / reference[mask]

    median_factors = np.nanmedian(ratio, axis=0)
    median_factors = np.where(np.isnan(median_factors), 1.0, median_factors)
    median_factors = np.clip(median_factors, 1.0 / clip, clip)

    return data * median_factors


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    hvg_method="combined",
    beta_shrink=0.04,
    shrink_thresh=0.6,
    diff_weight_decay=0.6,
    svd_weight=0.65,
    svd_components=None,
    iter_rescale_iter=2,
    column_scale_clip=2.0,
    row_scale_clip=1.5,
    gene_rescale=True,
    gene_rescale_clip=2.0,
    use_svd=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC diffusion
    pipeline (v3).  The function follows the “reverse‑normalisation”
    principle that preserves a Poisson loss well below the required bound
    while improving log‑space MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see `graphtools.Graph`).

    n_hvg : int or None
        Number of highly‑variable genes for graph building.
        Default: ``min(5000, int(0.30 * n_genes))``.

    hvg_method : {"combined", "disp", "var"}
        HVG selection strategy (combined = dispersion + variance).

    beta_shrink, shrink_thresh
        Conditional shrinkage of very small values (helps Poisson loss).

    diff_weight_decay
        Exponential decay factor for weighting diffusion steps.

    svd_weight
        Blending weight for the low‑rank SVD reconstruction (0 → no SVD,
        1 → only SVD).

    svd_components
        Number of SVD components; if ``None`` a default of 10 % of the
        smaller matrix dimension (≥30) is used.

    iter_rescale_iter
        Number of alternating column/row scaling iterations after diffusion
        (Sinkhorn‑style).  ``0`` disables this step.

    column_scale_clip, row_scale_clip
        Clip limits for column‑ and row‑wise scaling.

    gene_rescale, gene_rescale_clip
        Gene‑wise median rescaling after diffusion (helps MSE).

    use_svd
        Whether to perform the low‑rank SVD blending.

    verbose : bool
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Validation & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.025 * n_cells))          # ~2.5 % of cells
    if t is None:
        t = 3                                          # diffusion depth
    if decay is None:
        decay = 0.5                                    # kernel decay
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(5000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)                         # PCA for graph

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] params → knn:", knn,
              "t:", t, "decay:", decay, "diff_weight_decay:", diff_weight_decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd:", use_svd, "svd_weight:", svd_weight,
              "svd_components:", svd_components,
              "iter_rescale_iter:", iter_rescale_iter)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt (Anscombe) transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  No library‑size normalisation here (reverse‑normalisation).  The
    #    data is diffused in the stabilized space and only later scaled
    #    back to the original library sizes.
    # ------------------------------------------------------------------
    X_norm = X_sqrt               # keep the raw √‑values for graph building

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection (graph construction only)
    # ------------------------------------------------------------------
    if hvg_method == "combined":
        hvgs = _select_hvg_combined(X_norm, n_hvg)
    elif hvg_method == "disp":
        hvgs = _select_hvg_combined(X_norm, n_hvg)  # reuse same routine; default is combined
    else:   # variance‑only fallback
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
    diff_op = graph.diff_op    # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* √‑space data with weighted averaging
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average_including_self(
        X_norm, diff_op, t, weight_decay=diff_weight_decay
    )

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank SVD reconstruction + blending (optional)
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(30, int(0.10 * max_components))   # 10 % of smaller dim
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components (weight:", svd_weight, ")")

        svd_recon = _svd_reconstruct(data, svd_components, rnd)

        # Blend diffusion and SVD approximations
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 8️⃣  Gene‑wise median rescaling (helps MSE)
    # ------------------------------------------------------------------
    if gene_rescale:
        data = _genewise_median_rescale(
            data, X_norm, clip=gene_rescale_clip
        )

    # ------------------------------------------------------------------
    # 9️⃣  Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🔟  Inverse sqrt transform (≈ counts + 0.5)
    # ------------------------------------------------------------------
    data = np.square(data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Reverse the √‑space library normalisation:
    #       multiply each cell by its original library‑size (in √‑space).
    # ------------------------------------------------------------------
    libsize_sqrt = np.sqrt(X_arr.sum(axis=1) + 0.5)   # sqrt of original lib sizes (+0.5 ≈ bias)
    data = data * libsize_sqrt[:, None]

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Iterative column/row scaling to honour raw library‑size & gene‑sum
    # ------------------------------------------------------------------
    if iter_rescale_iter > 0:
        data = _iterative_rescale(
            data,
            X_arr,
            n_iter=iter_rescale_iter,
            clip=column_scale_clip,
        )
    else:
        # Fallback to the original two‑step scaling
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)
        data = _scale_rows_to_raw(data, X_arr, clip=row_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Final safety clamp (non‑negativity)
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return the denoised count matrix (same shape as input)
    # ------------------------------------------------------------------
    return data
