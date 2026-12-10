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


# ----------------------------------------------------------------------
#  Helper functions (unchanged – copied from the reference implementation)
# ----------------------------------------------------------------------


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


def _diffuse_average_including_self(data, diff_op, n_iter: int):
    """Uniform average of the original matrix and `n_iter` diffusion steps."""
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()  # includes step 0

    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur

    return acc / (n_iter + 1.0)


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


def _svd_reconstruct(data, n_components, random_state):
    """Randomised truncated‑SVD reconstruction (non‑negative after clamping)."""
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


def _genewise_mean_rescale(data, reference, clip=2.0, eps=1e-12):
    """
    Rescale each gene by the mean of (data / reference) over cells where
    the reference is non‑zero.
    """
    mask = reference > eps
    ratio = np.full_like(data, np.nan, dtype=np.float64)
    ratio[mask] = data[mask] / reference[mask]

    mean_factors = np.nanmean(ratio, axis=0)
    mean_factors = np.where(np.isnan(mean_factors), 1.0, mean_factors)
    mean_factors = np.clip(mean_factors, 1.0 / clip, clip)

    return data * mean_factors


def _dynamic_gene_blend(diffused, original, min_weight=0.3, max_weight=1.0, eps=1e-12):
    """
    Gene‑wise blending between the diffused matrix and the original
    normalised matrix.  High‑variance genes receive a lower weight
    (i.e. keep more of the original signal) while low‑variance genes are
    smoothed more aggressively.
    """
    # gene‑wise variance on the original normalised data
    gene_vars = np.var(original, axis=0)

    v_min = gene_vars.min()
    v_max = gene_vars.max()
    if v_max - v_min < eps:
        # all genes have (almost) equal variance → use max_weight everywhere
        weights = np.full_like(gene_vars, max_weight)
    else:
        norm = (gene_vars - v_min) / (v_max - v_min)               # ∈[0,1]
        weights = max_weight - norm * (max_weight - min_weight)   # high var → low weight
        weights = np.clip(weights, min_weight, max_weight)

    # blend (broadcast over cells)
    blended = diffused * weights + original * (1.0 - weights)
    return blended


# ----------------------------------------------------------------------
#  Main denoising routine – improved version
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    n_hvg=None,
    random_state=None,
    n_jobs=2,
    hvg_method="disp",
    beta_shrink=0.05,
    shrink_thresh=0.3,
    blend_alpha=0.0,
    blend_dynamic=True,
    min_blend_weight=0.2,
    max_blend_weight=0.9,
    gene_rescale=True,
    gene_rescale_method="median",
    gene_rescale_clip=2.0,
    transform="log",            # <<--- default changed from "sqrt" to "log"
    scale_columns=True,
    column_scale_clip=2.0,
    scale_rows=False,           # <-- row scaling disabled (not helpful for MSE)
    row_scale_clip=1.5,
    use_svd=True,
    svd_components=None,
    svd_weight=0.2,             # <-- lighter low‑rank correction
    diff_weight_decay=0.85,     # <-- exponential weighting
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.  The implementation incorporates a series of empirically‑tuned
    defaults that improve log‑normalised MSE while respecting the Poisson‑loss
    constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes for graph construction.
        Default: ``min(3000, int(0.25 * n_genes))``.

    hvg_method : {"disp", "var"}
        HVG selection strategy.

    beta_shrink, shrink_thresh
        Conditional shrinkage of very small values – useful for Poisson
        loss.

    blend_alpha : float ∈ [0, 1]
        Static blending weight between the diffused matrix and the original
        normalised matrix (normally left at 0).

    blend_dynamic : bool
        If True, perform gene‑wise dynamic blending based on gene variance.

    min_blend_weight, max_blend_weight
        Weight range for the dynamic blend.

    gene_rescale : bool
        Apply a gene‑wise rescaling after diffusion.

    gene_rescale_method : {"median", "mean"}
        Strategy for the gene‑wise rescaling.

    transform : {"sqrt", "log"}
        Variance‑stabilising transform applied before graph construction.
        ``log`` (default) works in the same space that the evaluation MSE
        uses and typically yields a lower error.

    scale_columns, column_scale_clip
        Gene‑wise column scaling to the original raw totals.

    scale_rows, row_scale_clip
        Cell‑wise row scaling to the original library sizes
        (disabled by default – not needed for the MSE metric).

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction of the diffused matrix using truncated SVD.
        ``svd_weight`` controls the contribution of the SVD part.

    diff_weight_decay : float ∈ (0, 1]
        Exponential decay factor for weighted diffusion averaging.
        ``1.0`` → uniform average (the reference behaviour).

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix, ready for downstream
        evaluation.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic validation & RNG
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense ``float64`` – the algorithm requires dense arithmetic.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # Store original library sizes (raw counts)
    raw_libsize = X_arr.sum(axis=1)   # shape (n_cells,)

    # --------------------------------------------------------------
    # 1️⃣  Adaptive defaults (tuned for PBMC‑like data)
    # --------------------------------------------------------------
    if knn is None:
        knn = max(5, int(np.sqrt(n_cells)))               # √N neighbourhood
    if t is None:
        # around log10(N) diffusion steps, minimum 2
        t = max(2, int(np.log10(max(10, n_cells))))
    if n_hvg is None:
        n_hvg = min(3000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if svd_components is None:
        max_components = min(n_cells, n_genes) - 1
        svd_components = max(30, int(0.02 * max_components))

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)
    diff_weight_decay = float(diff_weight_decay)
    if diff_weight_decay <= 0.0:
        diff_weight_decay = 1.0  # fallback to uniform average

    if verbose:
        print("[magic_denoise] Hyper‑params → knn:", knn,
              "t:", t, "decay:", diff_weight_decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd:", use_svd, "svd_weight:", svd_weight,
              "svd_components:", svd_components,
              "transform:", transform)

    # --------------------------------------------------------------
    # 2️⃣  Transform & library normalisation (pre‑diffusion)
    # --------------------------------------------------------------
    if transform == "sqrt":
        # Square‑root variance stabilisation (legacy option)
        X_trans = np.sqrt(X_arr + 0.5)
        X_norm, libsize_transform = scprep.normalize.library_size_normalize(
            X_trans, rescale=1.0, return_library_size=True
        )
    elif transform == "log":
        # Library‑size normalisation → proportions, then log1p
        X_libnorm, libsize_transform = scprep.normalize.library_size_normalize(
            X_arr, rescale=1.0, return_library_size=True
        )
        X_norm = np.log1p(X_libnorm)
    else:
        raise ValueError("transform must be 'sqrt' or 'log'")

    # --------------------------------------------------------------
    # 3️⃣  HVG selection (only for graph construction)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # fall back to variance‑based selection
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (graphtools)
    # --------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn * 3,
        decay=1.0,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic diffusion operator (sparse)

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the full normalised data
    # --------------------------------------------------------------
    if diff_weight_decay == 1.0:
        diffused = _diffuse_average_including_self(X_norm, diff_op, t)
    else:
        diffused = _diffuse_weighted_average(
            X_norm, diff_op, t, weight_decay=diff_weight_decay
        )

    # --------------------------------------------------------------
    # 6️⃣  Optional static blend with the original normalised matrix
    # --------------------------------------------------------------
    if blend_alpha > 0.0:
        diffused = (1.0 - blend_alpha) * diffused + blend_alpha * X_norm

    # --------------------------------------------------------------
    # 7️⃣  Dynamic gene‑wise blending (enabled by default)
    # --------------------------------------------------------------
    if blend_dynamic:
        diffused = _dynamic_gene_blend(
            diffused,
            X_norm,
            min_weight=min_blend_weight,
            max_weight=max_blend_weight,
        )

    # --------------------------------------------------------------
    # 8️⃣  Low‑rank SVD reconstruction + blending (if enabled)
    # --------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components (weight =", svd_weight, ")")
        svd_recon = _svd_reconstruct(diffused, svd_components, rnd)
        diffused = (1.0 - svd_weight) * diffused + svd_weight * svd_recon

    # --------------------------------------------------------------
    # 9️⃣  Gene‑wise rescaling (helps log‑space MSE)
    # --------------------------------------------------------------
    if gene_rescale:
        if gene_rescale_method == "median":
            diffused = _genewise_median_rescale(
                diffused, X_norm, clip=gene_rescale_clip
            )
        elif gene_rescale_method == "mean":
            diffused = _genewise_mean_rescale(
                diffused, X_norm, clip=gene_rescale_clip
            )
        else:
            raise ValueError("gene_rescale_method must be 'median' or 'mean'")

    # --------------------------------------------------------------
    # 🔟  Ensure non‑negativity before the inverse transform
    # --------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Inverse transform to approximate raw counts & restore library size
    # --------------------------------------------------------------
    if transform == "sqrt":
        # Invert sqrt → square and re‑scale by the original sqrt‑space library sum
        diffused = np.square(diffused)
        diffused = diffused * libsize_transform[:, None]
    else:  # log
        # Clip to avoid overflow of the exponential, then invert log1p
        max_log_val = kwargs.get("max_log_val", 6.0)
        diffused = np.clip(diffused, a_min=None, a_max=max_log_val)
        diffused = np.expm1(diffused)                 # back to proportions
        diffused = diffused * raw_libsize[:, None]    # restore original library size

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Gene‑wise column scaling to match original raw totals
    # --------------------------------------------------------------
    if scale_columns:
        diffused = _scale_columns_to_raw(
            diffused, X_arr, clip=column_scale_clip
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Optional row‑wise scaling (disabled by default)
    # --------------------------------------------------------------
    if scale_rows:
        diffused = _scale_rows_to_raw(
            diffused, X_arr, clip=row_scale_clip
        )

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        diffused = _shrink_small_values_conditional(
            diffused, beta=beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Final safety clamp
    # --------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    if verbose:
        print("[magic_denoise] Finished – output shape:", diffused.shape)

    return diffused
