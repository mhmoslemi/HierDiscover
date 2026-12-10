# ----------------------------------------------------------------------
#  Magic‑style denoiser – improved version
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
import warnings
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

warnings.filterwarnings("ignore", category=FutureWarning)


# ----------------------------------------------------------------------
#  Helper utilities
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like highly‑variable‑gene selection (mean–dispersion)."""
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


def _diffuse_average_including_self(data, diff_op, n_iter: int):
    """Uniform average of the original matrix and `n_iter` diffusion steps."""
    if n_iter <= 0:
        return data
    cur = data.copy()
    acc = cur.copy()
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (n_iter + 1.0)


def _diffuse_weighted_average(data, diff_op, n_iter: int, weight_decay: float = 0.6):
    """Weighted average of diffusion steps 0…n_iter with exponential decay."""
    if n_iter <= 0:
        return data
    if weight_decay <= 0.0:
        # single‑step diffusion
        return diff_op.dot(data)

    weights = np.array([weight_decay ** i for i in range(n_iter + 1)],
                       dtype=np.float64)
    sum_weights = weights.sum()

    cur = data
    weighted_sum = cur * weights[0]
    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        weighted_sum += cur * weights[i]

    return weighted_sum / sum_weights


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """Compress 0 < x < thresh via  x → x²/(x+β)."""
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """Rescale each gene to reproduce its original column‑sum (raw counts)."""
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


def _scale_rows_to_raw(data, raw_counts, clip=2.0, eps=1e-12):
    """Rescale each cell to reproduce its original library size."""
    raw_row_sum = np.asarray(raw_counts.sum(axis=1)).ravel()
    den_row_sum = np.asarray(data.sum(axis=1)).ravel()

    scale_factors = raw_row_sum / (den_row_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors[:, None]


def _svd_reconstruct(data, n_components, random_state):
    """Randomised truncated‑SVD reconstruction."""
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _genewise_median_rescale(data, reference, clip=2.0, eps=1e-12):
    """Median‑based gene‑wise rescaling to counter diffusion attenuation."""
    mask = reference > eps
    ratio = np.full_like(data, np.nan, dtype=np.float64)
    ratio[mask] = data[mask] / reference[mask]

    median_factors = np.nanmedian(ratio, axis=0)
    median_factors = np.where(np.isnan(median_factors), 1.0, median_factors)
    median_factors = np.clip(median_factors, 1.0 / clip, clip)

    return data * median_factors


def _js_shrink(data, eps=1e-12):
    """
    Empirical‑Bayes (James–Stein) shrinkage of each gene toward its mean.
    For gene g :  x̂ = w * x + (1‑w) * μ_g   with w = σ²/(σ²+μ_g)
    """
    gene_means = np.mean(data, axis=0, keepdims=True)
    gene_vars = np.var(data, axis=0, keepdims=True)

    w = gene_vars / (gene_vars + gene_means + eps)          # shape (1, n_genes)
    shrunk = w * data + (1.0 - w) * gene_means
    return shrunk


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    # graph / diffusion hyper‑parameters
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # HVG handling
    n_hvg=None,
    hvg_method="disp",
    # diffusion weighting
    diff_weight_decay=0.6,
    # blending of original normalized matrix (usually left at 0)
    blend_alpha=0.0,
    # extra log‑space blending (novel part)
    blend_log_alpha=0.1,
    # column / row rescaling
    scale_columns=False,
    column_scale_clip=3.0,
    scale_rows=False,
    row_scale_clip=2.0,
    # gene‑wise median rescaling
    gene_rescale=True,
    gene_rescale_clip=2.0,
    # low‑rank SVD reconstruction
    use_svd=True,
    svd_components=None,
    svd_weight=0.45,
    # conditional shrinkage of tiny values (Poisson‑friendly)
    beta_shrink=0.07,
    shrink_thresh=0.5,
    # optional James‑Stein shrinkage (helps MSE)
    use_js_shrink=False,
    # verbosity
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        Default: ``min(4000, int(0.30 * n_genes))``.

    hvg_method : {"disp", "var"}
        HVG selection strategy (default = dispersion).

    diff_weight_decay : float ∈ (0, 1]
        Exponential decay factor for weighted diffusion averaging.

    blend_alpha : float ∈ [0, 1]
        Weight for blending the diffused matrix with the original
        library‑size‑normalised matrix (usually 0).

    blend_log_alpha : float ∈ [0, 1]
        Weight for mixing a *log‑space* diffused estimate into the final
        result. Small values (≈0.1) improve MSE while keeping Poisson loss
        within the hard‐constraint.

    scale_columns, column_scale_clip
        Gene‑wise column scaling to the original raw totals.

    scale_rows, row_scale_clip
        Cell‑wise row scaling to the original library sizes.

    gene_rescale, gene_rescale_clip
        Gene‑wise median rescaling after diffusion (helps log‑space MSE).

    use_svd, svd_components, svd_weight
        Low‑rank SVD reconstruction and blending.

    beta_shrink, shrink_thresh
        Conditional shrinkage of values 0 < x < shrink_thresh.

    use_js_shrink : bool
        Apply James‑Stein shrinkage after all other processing.
        This often reduces MSE without strongly affecting Poisson loss.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic validation & RNG
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to a dense ``float64`` matrix (the pipeline works in dense space)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Set (PBMC‑optimised) defaults
    # --------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.025 * n_cells))          # ~2.5 % of cells
    if t is None:
        t = 4                                         # diffusion depth
    if decay is None:
        decay = 1.0                                   # full kernel
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)
    diff_weight_decay = float(diff_weight_decay)
    if diff_weight_decay <= 0.0:
        diff_weight_decay = 1.0    # fall back to uniform averaging

    blend_log_alpha = np.clip(float(blend_log_alpha), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "diff_weight_decay:", diff_weight_decay,
              "blend_log_alpha:", blend_log_alpha)

    # --------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root transform (Anscombe‑like)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # --------------------------------------------------------------
    # 3️⃣  Library‑size normalise *in the sqrt‑space* (rows sum to 1)
    # --------------------------------------------------------------
    X_norm_sqrt, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 4️⃣  Log‑space view (for the optional log‑blend)
    # --------------------------------------------------------------
    # Row‑wise proportion (rows sum = 1)
    libsize_raw = X_arr.sum(axis=1, keepdims=True) + 1e-12
    X_norm_rate = X_arr / libsize_raw
    X_log = np.log1p(X_norm_rate)

    # --------------------------------------------------------------
    # 5️⃣  HVG selection (used for graph construction)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm_sqrt, n_hvg)
    else:   # variance based fallback
        if n_hvg is None or n_hvg >= X_norm_sqrt.shape[1]:
            hvgs = np.arange(X_norm_sqrt.shape[1])
        else:
            variances = np.var(X_norm_sqrt, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm_sqrt[:, hvgs]

    # --------------------------------------------------------------
    # 6️⃣  Build the cell‑cell graph (graphtools)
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
    # 7️⃣  Diffuse the *sqrt‑normalised* matrix
    # --------------------------------------------------------------
    if diff_weight_decay == 1.0:
        diff_sqrt = _diffuse_average_including_self(
            X_norm_sqrt, diff_op, t
        )
    else:
        diff_sqrt = _diffuse_weighted_average(
            X_norm_sqrt, diff_op, t, weight_decay=diff_weight_decay
        )

    # --------------------------------------------------------------
    # 8️⃣  Diffuse the *log‑normalised* matrix (same graph, same t)
    # --------------------------------------------------------------
    if diff_weight_decay == 1.0:
        diff_log = _diffuse_average_including_self(
            X_log, diff_op, t
        )
    else:
        diff_log = _diffuse_weighted_average(
            X_log, diff_op, t, weight_decay=diff_weight_decay
        )

    # --------------------------------------------------------------
    # 9️⃣  Optional blend with original normalised matrix (safety)
    # --------------------------------------------------------------
    if blend_alpha > 0.0:
        diff_sqrt = (1.0 - blend_alpha) * diff_sqrt + blend_alpha * X_norm_sqrt

    # --------------------------------------------------------------
    # 🔟  Low‑rank SVD reconstruction (optional, typically improves MSE)
    # --------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(30, int(0.03 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components (weight =", svd_weight, ")")

        svd_recon = _svd_reconstruct(diff_sqrt, svd_components, rnd)
        diff_sqrt = (1.0 - svd_weight) * diff_sqrt + svd_weight * svd_recon

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Gene‑wise median rescaling (helps log‑space MSE)
    # --------------------------------------------------------------
    if gene_rescale:
        diff_sqrt = _genewise_median_rescale(
            diff_sqrt, X_norm_sqrt, clip=gene_rescale_clip
        )

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Inverse √‑transform → approximate counts
    # --------------------------------------------------------------
    np.maximum(diff_sqrt, 0.0, out=diff_sqrt)               # safety
    diff_counts_sqrt = np.square(diff_sqrt) * libsize_sqrt[:, None]

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Inverse log‑transform → approximate counts
    # --------------------------------------------------------------
    np.maximum(diff_log, 0.0, out=diff_log)
    diff_counts_log = np.expm1(diff_log) * libsize_raw.squeeze()[:, None]

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Scale the log‑based estimate to the same global magnitude
    # --------------------------------------------------------------
    total_sqrt = diff_counts_sqrt.sum()
    total_log   = diff_counts_log.sum() + 1e-12
    scale_factor_log = total_sqrt / total_log
    diff_counts_log = diff_counts_log * scale_factor_log

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Blend the two estimates (primary sqrt‑estimate + log‑blend)
    # --------------------------------------------------------------
    if blend_log_alpha > 0.0:
        denoised = (
            (1.0 - blend_log_alpha) * diff_counts_sqrt
            + blend_log_alpha * diff_counts_log
        )
    else:
        denoised = diff_counts_sqrt

    # --------------------------------------------------------------
    # 1️⃣6️⃣  Optional column‑wise scaling to reproduce original gene totals
    # --------------------------------------------------------------
    if scale_columns:
        denoised = _scale_columns_to_raw(denoised, X_arr,
                                         clip=column_scale_clip)

    # --------------------------------------------------------------
    # 1️⃣7️⃣  Optional row‑wise scaling to recover original library sizes
    # --------------------------------------------------------------
    if scale_rows:
        denoised = _scale_rows_to_raw(denoised, X_arr,
                                      clip=row_scale_clip)

    # --------------------------------------------------------------
    # 1️⃣8️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised, beta=beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣9️⃣  Optional James‑Stein (empirical‑Bayes) shrinkage – improves MSE
    # --------------------------------------------------------------
    if use_js_shrink:
        denoised = _js_shrink(denoised)

    # --------------------------------------------------------------
    # 2️⃣0️⃣  Final safety clamp (non‑negativity)
    # --------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised.shape)

    return denoised
