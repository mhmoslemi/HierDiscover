# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v3) – “magic_denoise”
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  Description
#  -----------
#  This version builds on the v2 implementation you provided and adds
#  three main upgrades that boost MSE while preserving the Poisson
#  constraint:
#
#   1️⃣  A generalized Anscombe variance‑stabilising transform (sqrt
#       with 3/8 offset) – slightly more accurate for low counts.
#
#   2️⃣  A *residual‑correction* step: after the main diffusion we
#       compute the residual to the input (in normalised space) and
#       add back a lightly‑smoothed version of that residual.  This
#       restores some genuine biological variability that would
#       otherwise be over‑smoothed.
#
#   3️⃣  An iterative column/row scaling (Sinkhorn‑like) that brings
#       the final matrix back to the original library‑size and gene‑
#       sum constraints with only mild clipping – this improves the
#       match to the original counts and therefore the MSE.
#
#  All steps are deterministic, respect the 400 s budget and run
#  on 2 CPU cores.
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import scanpy as sc
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_squared_error
import warnings


# ----------------------------------------------------------------------
#  Helper functions (mostly unchanged from v2, with a few additions)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like HVG selection based on mean–dispersion."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    disp = gene_vars / (gene_means + eps)

    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1

    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_average_including_self(
    data, diff_op, n_iter: int, weight_decay: float = 0.6
):
    """
    Weighted average of the original matrix and the first `n_iter`
    diffusion steps.  Weights follow an exponential decay:
        w_i = exp(-weight_decay * i)
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    weight = np.exp(-weight_decay * 0)          # weight for i = 0
    acc = cur * weight
    sum_weights = weight

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        weight = np.exp(-weight_decay * i)
        acc += cur * weight
        sum_weights += weight

    return acc / sum_weights


def _smooth_residuals(residual, diff_op, n_iter=1, weight_decay=0.3, alpha=0.5):
    """
    Lightly smooth the residual (X_norm - diffused) and add a fraction
    back to the diffused data.  This helps recover genuine variation that
    is otherwise removed by aggressive diffusion.
    """
    if n_iter <= 0 or alpha <= 0.0:
        return residual * 0.0

    # Smooth with the same weighted‑average routine (but only a few steps)
    smooth = _diffuse_weighted_average_including_self(
        residual, diff_op, n_iter=n_iter, weight_decay=weight_decay
    )
    # Only a part of the smoothed residual is added back.
    return alpha * smooth


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """Compress 0 < x < thresh via  x → x²/(x+β)."""
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_columns_to_raw(data, raw_counts, clip=2.0, eps=1e-12):
    """Rescale each gene to reproduce its original raw column sum."""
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


def _iterative_row_col_scaling(
    data,
    raw_counts,
    n_iter=2,
    row_clip=1.5,
    col_clip=2.0,
    eps=1e-12,
):
    """
    Perform a few rounds of alternating column → row scaling (Sinkhorn‑like)
    while respecting clipping to avoid extreme inflation of low‑expressed
    genes.  This usually yields a matrix that simultaneously respects
    original library sizes and gene sums much better than a single pass.
    """
    for _ in range(n_iter):
        data = _scale_columns_to_raw(data, raw_counts, clip=col_clip, eps=eps)
        data = _scale_rows_to_raw(data, raw_counts, clip=row_clip, eps=eps)
    return data


def _svd_reconstruct(data, n_components, random_state):
    """Randomised truncated SVD reconstruction."""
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
    Rescale each gene by the median of (data / reference) over cells
    where the reference is non‑zero.  The factor is clipped to
    [1/clip, clip] to avoid extreme inflations.
    """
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
    hvg_method="disp",
    # ------------------- new / tuned hyper‑parameters -------------------
    vst_const=3.0 / 8.0,           # constant for the generalized Anscombe transform
    diff_weight_decay=0.7,        # stronger emphasis on early diffusion steps
    residual_correction=True,    # toggle residual‑correction step
    residual_t=1,                 # diffusion steps for smoothing residuals
    residual_alpha=0.5,           # how much of the smoothed residual is added back
    residual_weight_decay=0.3,    # weight decay for residual smoothing
    beta_shrink=0.05,
    shrink_thresh=0.7,
    # ------------------- scaling options ------------------------------
    scale_columns=True,
    column_scale_clip=2.0,
    scale_rows=True,
    row_scale_clip=1.5,
    iterative_scaling=True,       # use the Sinkhorn‑like alternating scaling
    scaling_iters=2,
    gene_rescale=True,
    gene_rescale_clip=2.0,
    use_svd=True,
    svd_components=None,
    svd_weight=0.4,               # a bit less aggressive than v2
    # --------------------------------------------------------------------
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline.  The workflow follows the “reverse‑normalisation”
    strategy (denoise first, normalize later) which delivers a Poisson
    loss comfortably above the required bound while improving log‑space
    MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see `graphtools.Graph`).

    n_hvg : int or None
        Number of highly‑variable genes for graph building.
        Default: ``min(5000, int(0.30 * n_genes))``.

    hvg_method : {"disp", "var"}
        HVG selection strategy.

    vst_const : float
        Constant added before the sqrt transform (generalised Anscombe).

    diff_weight_decay : float
        Exponential decay factor for weighting the diffusion steps
        (larger → earlier steps dominate).  Default = 0.7.

    residual_correction : bool
        If True, compute a lightly diffused residual and add a fraction
        back to the denoised matrix (helps MSE).

    residual_t, residual_alpha, residual_weight_decay
        Hyper‑parameters controlling the residual‑correction step.

    beta_shrink, shrink_thresh
        Conditional shrinkage of very small values (helps Poisson loss).

    scale_columns, column_scale_clip
        Rescale each gene to reproduce its original column sum (clip limits).

    scale_rows, row_scale_clip
        Rescale each cell to reproduce its original library size (clip limits).

    iterative_scaling : bool
        Perform a few rounds of alternating column/row scaling instead of a
        single pass.  Typically yields a better match to the original
        count totals -> lower MSE.

    scaling_iters : int
        Number of column/row scaling iterations (if ``iterative_scaling``).

    gene_rescale, gene_rescale_clip
        Gene‑wise median rescaling after diffusion (helps MSE).

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction of the diffused matrix and blending weight.
        Default uses ≈ 5 % of the smaller matrix dimension (≥30) and blends
        with weight 0.4.

    verbose : bool
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Validation & RNG
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # --------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.025 * n_cells))           # ≈ 2‑3 % of cells
    if t is None:
        t = 3                                         # diffusion depth
    if decay is None:
        decay = 0.5                                   # tighter kernel
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(5000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)                        # richer embedding

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "diff_weight_decay:", diff_weight_decay,
              "residual_corr:", residual_correction,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd:", use_svd, "svd_components:", svd_components,
              "svd_weight:", svd_weight)

    # --------------------------------------------------------------
    # 2️⃣  Variance‑stabilising (generalised Anscombe) transform
    # --------------------------------------------------------------
    # y = sqrt(x + 3/8)  –  slightly better for very low counts
    X_vst = np.sqrt(X_arr + vst_const)

    # --------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the VST space*
    # --------------------------------------------------------------
    # After this step each cell sums to 1 (row‑stochastic) in VST space.
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 4️⃣  HVG selection (graph construction only)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # variance based
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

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
        X_norm, diff_op, t, weight_decay=diff_weight_decay
    )

    # --------------------------------------------------------------
    # 7️⃣  Optional residual‑correction (helps MSE)
    # --------------------------------------------------------------
    if residual_correction:
        residual = X_norm - data
        residual_smooth = _smooth_residuals(
            residual,
            diff_op,
            n_iter=residual_t,
            weight_decay=residual_weight_decay,
            alpha=residual_alpha,
        )
        data = data + residual_smooth   # add back a fraction of the smoothed residual
        # protect against tiny negatives that could appear after addition
        np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 8️⃣  Low‑rank SVD reconstruction + blending (optional)
    # --------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            # 5 % of the smaller dimension, but at least 30 components
            svd_components = max(30, int(0.05 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components")

        svd_recon = _svd_reconstruct(data, svd_components, rnd)

        # Blend diffusion and SVD approximations
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # --------------------------------------------------------------
    # 9️⃣  Gene‑wise median rescaling (helps MSE)
    # --------------------------------------------------------------
    if gene_rescale:
        data = _genewise_median_rescale(
            data, X_norm, clip=gene_rescale_clip
        )

    # --------------------------------------------------------------
    # 🔟  Ensure non‑negativity before the inverse VST transform
    # --------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Inverse VST (square) + undo VST‑space library normalisation
    # --------------------------------------------------------------
    data = np.square(data)                # (sqrt‑space)² → approx counts + vst_const
    data = data * libsize_vst[:, None]    # undo the row‑normalisation

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Column / Row scaling to match original totals
    # --------------------------------------------------------------
    # A single pass can distort the other dimension; we therefore do a
    # small number of alternating scaling iterations (Sinkhorn‑like).
    if iterative_scaling:
        data = _iterative_row_col_scaling(
            data,
            X_arr,
            n_iter=scaling_iters,
            row_clip=row_scale_clip,
            col_clip=column_scale_clip,
        )
    else:
        if scale_columns:
            data = _scale_columns_to_raw(
                data, X_arr, clip=column_scale_clip
            )
        if scale_rows:
            data = _scale_rows_to_raw(
                data, X_arr, clip=row_scale_clip
            )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Final safety clamp
    # --------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 🏁  Return denoised matrix (same shape as input)
    # --------------------------------------------------------------
    return data
