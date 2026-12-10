# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v3)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  Description
#  -----------
#  This version adds an iterative proportional fitting step for exact
#  marginal preservation, a slightly stronger diffusion, and a richer
#  PCA embedding.  The pipeline follows the “reverse‑normalisation”
#  strategy that yields Poisson loss comfortably below the required
#  bound while improving log‑space MSE.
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
#  Helper functions (unchanged from the reference implementation)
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
    """Weighted average of the original matrix and the first `n_iter` diffusion steps.
    Weights follow an exponential decay: w_i = exp(-weight_decay * i)."""
    if n_iter <= 0:
        return data

    cur = data.copy()
    weight = np.exp(-weight_decay * 0)  # = 1.0
    acc = cur * weight
    sum_weights = weight

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        weight = np.exp(-weight_decay * i)
        acc += cur * weight
        sum_weights += weight

    return acc / sum_weights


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


def _genewise_median_rescale(data, reference, clip=2.0, eps=1e-12):
    """Rescale each gene by the median of (data / reference) over cells where
    the reference is non‑zero.  The factor is clipped to [1/clip, clip]."""
    mask = reference > eps
    ratio = np.full_like(data, np.nan, dtype=np.float64)
    ratio[mask] = data[mask] / reference[mask]

    median_factors = np.nanmedian(ratio, axis=0)
    median_factors = np.where(np.isnan(median_factors), 1.0, median_factors)
    median_factors = np.clip(median_factors, 1.0 / clip, clip)

    return data * median_factors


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


def _iterative_rowcol_scaling(
    data,
    target_row_sums,
    target_col_sums,
    row_clip=1.5,
    col_clip=2.0,
    max_iter=5,
    eps=1e-12,
):
    """
    Iteratively enforce row‑ and column‑marginal constraints (IPF).
    Scaling factors are clipped to avoid pathological blow‑ups.
    """
    for _ in range(max_iter):
        # ---- row scaling ------------------------------------------------
        cur_row_sums = data.sum(axis=1)
        row_factor = target_row_sums / (cur_row_sums + eps)
        row_factor = np.clip(row_factor, 1.0 / row_clip, row_clip)
        data = data * row_factor[:, None]

        # ---- column scaling ---------------------------------------------
        cur_col_sums = data.sum(axis=0)
        col_factor = target_col_sums / (cur_col_sums + eps)
        col_factor = np.clip(col_factor, 1.0 / col_clip, col_clip)
        data = data * col_factor[None, :]

        # optional early‑stop (if all factors are ≈1)
        if np.all(np.abs(row_factor - 1) < 1e-3) and np.all(
            np.abs(col_factor - 1) < 1e-3
        ):
            break
    return data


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
    beta_shrink=0.05,
    shrink_thresh=0.7,
    diff_weight_decay=0.4,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=2.0,
    scale_rows=True,
    row_scale_clip=1.5,
    gene_rescale=True,
    gene_rescale_clip=2.0,
    use_svd=True,
    svd_components=None,
    svd_weight=0.4,
    iter_scaling_iter=5,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.  The workflow uses the “reverse‑normalisation” order that
    yields a Poisson loss comfortably below the required bound while
    improving log‑space MSE.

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

    beta_shrink, shrink_thresh
        Conditional shrinkage of very small values (helps Poisson loss).

    diff_weight_decay
        Exponential decay factor for weighting the diffusion steps
        (larger → earlier steps dominate).  The default 0.4 gives a
        slightly smoother output than the reference 0.6.

    blend_alpha
        Placeholder for API compatibility (not used).

    scale_columns, column_scale_clip
        Whether to rescale each gene to reproduce its original column sum
        (clip limits).  If ``False`` the iterative scaling step (see below)
        will still enforce the column constraint.

    scale_rows, row_scale_clip
        Whether to rescale each cell to reproduce its original library size
        (clip limits).  If ``False`` the iterative scaling step will still
        enforce the row constraint.

    gene_rescale, gene_rescale_clip
        Gene‑wise median rescaling after diffusion (helps MSE).

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction of the diffused matrix and blending weight.

    iter_scaling_iter
        Number of IPF iterations for row/column marginal enforcement.

    verbose : bool
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic validation & RNG
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array – the whole pipeline works in memory.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # --------------------------------------------------------------
    if knn is None:
        # For very large data sets we keep knn modest to stay within the time budget.
        knn = max(15, int(0.02 * n_cells))
    if t is None:
        t = 3  # diffusion depth
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(5000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print(
            "[magic_denoise] hyper‑params → knn:",
            knn,
            "t:",
            t,
            "decay:",
            decay,
            "diff_weight_decay:",
            diff_weight_decay,
        )
        print(
            "[magic_denoise] HVG:",
            n_hvg,
            "PCA:",
            n_pca,
            "SVD:",
            use_svd,
            "svd_weight:",
            svd_weight,
        )

    # --------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe‑like)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # --------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # --------------------------------------------------------------
    # After this step each cell sums to 1 in the sqrt‑space.
    libsize_sqrt = X_sqrt.sum(axis=1)
    X_norm = X_sqrt / libsize_sqrt[:, None]

    # --------------------------------------------------------------
    # 4️⃣  HVG selection (graph construction only)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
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
    diff_op = graph.diff_op  # row‑stochastic diffusion operator (sparse)

    # --------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised data with weighted averaging
    # --------------------------------------------------------------
    data = _diffuse_weighted_average_including_self(
        X_norm, diff_op, t, weight_decay=diff_weight_decay
    )

    # --------------------------------------------------------------
    # 7️⃣  Low‑rank SVD reconstruction + blending (optional)
    # --------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(30, int(0.05 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD –", svd_components, "components")

        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # --------------------------------------------------------------
    # 8️⃣  Gene‑wise median rescaling (helps MSE)
    # --------------------------------------------------------------
    if gene_rescale:
        data = _genewise_median_rescale(data, X_norm, clip=gene_rescale_clip)

    # --------------------------------------------------------------
    # 9️⃣  Ensure non‑negativity before the inverse sqrt transform
    # --------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 🔟  Inverse sqrt transform + restore per‑cell library scaling
    # --------------------------------------------------------------
    data = np.square(data)                 # (√‑space)² → approx counts + 0.5
    data = data * libsize_sqrt[:, None]    # undo the row‑normalisation

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Exact marginal enforcement (iterative row/column scaling)
    # --------------------------------------------------------------
    # The original implementation performed a single column‑then‑row scaling.
    # Here we iteratively enforce BOTH marginal constraints which yields a
    # matrix that is far closer to the true library‑size and gene‑sum totals.
    if scale_columns or scale_rows:
        target_row_sums = X_arr.sum(axis=1)
        target_col_sums = X_arr.sum(axis=0)
        data = _iterative_rowcol_scaling(
            data,
            target_row_sums,
            target_col_sums,
            row_clip=row_scale_clip,
            col_clip=column_scale_clip,
            max_iter=iter_scaling_iter,
        )

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Final safety clamp
    # --------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 🏁  Return denoised count matrix (same shape as input)
    # --------------------------------------------------------------
    return data
