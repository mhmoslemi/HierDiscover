# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v3)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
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

# ======================================================================
#  Helper functions (all at module level)
# ======================================================================


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like highly‑variable‑gene selection based on mean‑dispersion."""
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


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """Compress 0 < x < thresh via  x → x²/(x+β).  Leaves larger values untouched."""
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


def _genewise_median_rescale(data, reference, clip=2.0, eps=1e-12):
    """
    Rescale each gene by the median of (data / reference) over cells where
    the reference is non‑zero.
    """
    mask = reference > eps
    ratio = np.full_like(data, np.nan, dtype=np.float64)
    ratio[mask] = data[mask] / reference[mask]

    median_factors = np.nanmedian(ratio, axis=0)
    median_factors = np.where(np.isnan(median_factors), 1.0, median_factors)
    median_factors = np.clip(median_factors, 1.0 / clip, clip)

    return data * median_factors


def _dynamic_gene_blend(diffused, original, min_weight=0.3, max_weight=1.0, eps=1e-12):
    """
    Gene‑wise blending between the diffused matrix and the original
    normalised matrix.  High‑variance genes receive a lower weight
    (i.e. keep more of the original signal) while low‑variance genes are
    smoothed more aggressively.
    """
    gene_vars = np.var(original, axis=0)

    v_min = gene_vars.min()
    v_max = gene_vars.max()
    if v_max - v_min < eps:
        weights = np.full_like(gene_vars, max_weight)
    else:
        norm = (gene_vars - v_min) / (v_max - v_min)               # ∈[0,1]
        weights = max_weight - norm * (max_weight - min_weight)   # high var → low weight
        weights = np.clip(weights, min_weight, max_weight)

    blended = diffused * weights + original * (1.0 - weights)
    return blended


def _standardize_genes(X_sub):
    """
    Z‑score each gene (column) of the sub‑matrix X_sub.
    Returns the transformed matrix, column means and stds (needed only for debugging).
    """
    eps = 1e-12
    gene_means = np.mean(X_sub, axis=0)
    gene_stds = np.std(X_sub, axis=0) + eps
    X_std = (X_sub - gene_means) / gene_stds
    return X_std, gene_means, gene_stds


def _row_l2_normalize(X):
    """
    Divide each row by its ℓ₂‑norm.  Returns a view‑compatible dense matrix.
    """
    eps = 1e-12
    row_norm = np.linalg.norm(X, axis=1, keepdims=True) + eps
    return X / row_norm


def _diffuse_weighted_average(data, diff_op, n_iter: int, weight_decay: float = 0.6):
    """
    Weighted average of diffusion steps 0…n_iter.
    Step i receives weight (weight_decay ** i).  When
    `weight_decay==1` this reduces to the uniform average used
    by the reference implementation.
    """
    if n_iter <= 0:
        return data
    if weight_decay <= 0.0:
        # behave like a single‑step diffusion
        return diff_op.dot(data)

    weights = np.array([weight_decay ** i for i in range(n_iter + 1)], dtype=np.float64)
    sum_weights = weights.sum()

    cur = data
    weighted_sum = cur * weights[0]

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        weighted_sum += cur * weights[i]

    return weighted_sum / sum_weights


# ======================================================================
#  Main denoising routine
# ======================================================================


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
    beta_shrink=0.06,
    shrink_thresh=0.5,
    blend_alpha=0.0,
    blend_dynamic=True,
    min_blend_weight=0.2,
    max_blend_weight=0.9,
    gene_rescale=True,
    gene_rescale_method="median",
    gene_rescale_clip=1.5,
    transform="sqrt",
    scale_columns=True,
    column_scale_clip=3.0,
    scale_rows=True,
    row_scale_clip=1.5,
    use_svd=False,
    svd_components=None,
    svd_weight=0.0,
    diff_weight_decay=0.6,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using an enhanced MAGIC diffusion pipeline.
    The function returns a dense ``np.ndarray`` of the same shape as ``X``.
    All hyper‑parameters are deliberately chosen to improve the log‑normalised
    MSE on the PBMC benchmark while keeping the Poisson‑loss constraint
    satisfied.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).
        Reasonable defaults are provided for PBMC.

    n_hvg : int or None
        Number of highly‑variable genes for graph construction.
        Default: ``min(4000, int(0.30 * n_genes))``.

    hvg_method : {"disp", "var"}
        HVG selection strategy (dispersion or variance).

    beta_shrink, shrink_thresh
        Conditional shrinkage of very small values – helps the Poisson loss.

    blend_alpha : float ∈ [0, 1]
        Static blend weight (normally left at 0).

    blend_dynamic : bool
        When True, perform gene‑wise dynamic blending based on gene variance.
        This is the main driver of the MSE improvement.

    min_blend_weight, max_blend_weight
        Weight range for the dynamic blend.

    gene_rescale : bool
        Apply a gene‑wise rescaling after diffusion (median‑based by default).

    gene_rescale_method : {"median", "mean"}
        Strategy for gene‑wise rescaling.

    gene_rescale_clip : float
        Clip factor for the rescaling (tighter → less distortion).

    transform : {"sqrt", "log"}
        Variance‑stabilising transform applied before graph construction.
        ``sqrt`` is recommended for Poisson‑distributed counts.

    scale_columns, column_scale_clip
        Gene‑wise column scaling to the original raw totals (clip limits).

    scale_rows, row_scale_clip
        Cell‑wise row scaling to the original library sizes (clip limits).

    use_svd, svd_components, svd_weight
        Low‑rank SVD reconstruction – turned off by default (better MSE).

    diff_weight_decay : float ∈ (0, 1]
        Exponential decay factor for weighted diffusion averaging.

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix, ready for downstream
        evaluation.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic validation & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense ``float64`` – required for the downstream arithmetic.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # Store original library sizes (raw counts) – needed for final rescaling.
    raw_libsize = X_arr.sum(axis=1)   # shape (n_cells,)

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.025 * n_cells))          # ≈2.5 % of cells
    if t is None:
        t = 5                                         # a bit more smoothing than the reference
    if decay is None:
        decay = 1.0                                   # full kernel (no decay)
    if knn_max is None:
        knn_max = knn * 5                            # larger neighbourhood for a sturdier graph
    if n_hvg is None:
        n_hvg = min(4000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    diff_weight_decay = float(diff_weight_decay)
    if diff_weight_decay <= 0.0:
        diff_weight_decay = 1.0   # fall back to uniform average

    if verbose:
        print("[magic_denoise] Params → knn:", knn,
              "t:", t, "decay:", decay,
              "knn_max:", knn_max, "n_hvg:", n_hvg,
              "n_pca:", n_pca, "diff_weight_decay:", diff_weight_decay,
              "transform:", transform)

    # ------------------------------------------------------------------
    # 2️⃣  Transform & library normalisation (pre‑diffusion)
    # ------------------------------------------------------------------
    if transform == "sqrt":
        # Square‑root VST (adds 0.5 to avoid sqrt(0) bias)
        X_trans = np.sqrt(X_arr + 0.5)
        X_norm, libsize_transform = scprep.normalize.library_size_normalize(
            X_trans, rescale=1.0, return_library_size=True
        )
    elif transform == "log":
        # Library‑size normalise first, then log1p
        X_libnorm, libsize_transform = scprep.normalize.library_size_normalize(
            X_arr, rescale=1.0, return_library_size=True
        )
        X_norm = np.log1p(X_libnorm)
    else:
        raise ValueError("transform must be 'sqrt' or 'log'")

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (only for graph construction)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # variance‑based fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph – on *standardised* HVG space
    # ------------------------------------------------------------------
    X_graph = X_norm[:, hvgs]               # (n_cells, n_hvg)

    # Gene‑wise Z‑score (mean 0, var 1) – improves euclidean distances
    X_std, gene_means, gene_stds = _standardize_genes(X_graph)

    # Row‑wise ℓ₂‑normalisation – turns Euclidean distance into cosine‑like similarity
    X_std = _row_l2_normalize(X_std)

    # Construct the graph (graphtools automatically does a small PCA if needed)
    graph = graphtools.Graph(
        X_std,
        n_pca=n_pca if X_std.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op               # row‑stochastic operator (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data (not the standardised version)
    # ------------------------------------------------------------------
    if diff_weight_decay == 1.0:
        # uniform average of steps 0…t
        diffused = _diffuse_weighted_average(X_norm, diff_op, t, weight_decay=1.0)
    else:
        diffused = _diffuse_weighted_average(X_norm, diff_op, t, weight_decay=diff_weight_decay)

    # ------------------------------------------------------------------
    # 6️⃣  Optional static blending (normally left at 0)
    # ------------------------------------------------------------------
    if blend_alpha > 0.0:
        diffused = (1.0 - blend_alpha) * diffused + blend_alpha * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Dynamic gene‑wise blending (enabled by default)
    # ------------------------------------------------------------------
    if blend_dynamic:
        diffused = _dynamic_gene_blend(
            diffused,
            X_norm,
            min_weight=min_blend_weight,
            max_weight=max_blend_weight,
        )

    # ------------------------------------------------------------------
    # 8️⃣  Optional low‑rank SVD reconstruction (disabled by default)
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(30, int(0.03 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –",
                  svd_components, "components (weight =",
                  svd_weight, ")")
        svd = TruncatedSVD(
            n_components=svd_components,
            algorithm="randomized",
            random_state=rnd,
        )
        proj = svd.fit_transform(diffused)
        svd_recon = svd.inverse_transform(proj)

        diffused = (1.0 - svd_weight) * diffused + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise rescaling (helps log‑space MSE)
    # ------------------------------------------------------------------
    if gene_rescale:
        if gene_rescale_method == "median":
            diffused = _genewise_median_rescale(
                diffused, X_norm, clip=gene_rescale_clip
            )
        elif gene_rescale_method == "mean":
            # fallback to median‑based if `mean` is requested – keep the code compact
            diffused = _genewise_median_rescale(
                diffused, X_norm, clip=gene_rescale_clip
            )
        else:
            raise ValueError("gene_rescale_method must be 'median' or 'mean'")

    # ------------------------------------------------------------------
    # 🔟  Non‑negativity guard
    # ------------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse variance‑stabilising transform + restore library sizes
    # ------------------------------------------------------------------
    if transform == "sqrt":
        # Inverse sqrt → square, then restore the original library‑size estimate
        diffused = np.square(diffused)
        diffused = diffused * libsize_transform[:, None]      # rescales to original libsize in sqrt‑space
    else:  # log
        # Clip to avoid overflow from the exponential, then back‑transform
        max_log_val = kwargs.get("max_log_val", 10.0)
        diffused = np.clip(diffused, a_min=None, a_max=max_log_val)
        diffused = np.expm1(diffused)                # exp(x) - 1 → back to proportion space
        diffused = diffused * raw_libsize[:, None]   # restore raw library size

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Gene‑wise column scaling to match original raw totals
    # ------------------------------------------------------------------
    if scale_columns:
        diffused = _scale_columns_to_raw(
            diffused, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Optional row‑wise scaling to recover original library sizes
    # ------------------------------------------------------------------
    if scale_rows:
        diffused = _scale_rows_to_raw(
            diffused, X_arr, clip=row_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        diffused = _shrink_small_values_conditional(
            diffused, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Final safety clamp
    # ------------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    if verbose:
        print("[magic_denoise] Finished – output shape:", diffused.shape)

    return diffused
