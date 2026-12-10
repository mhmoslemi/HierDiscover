# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (v3)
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
#  Helper functions (same as in the reference implementation)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like HVG selection based on mean‑dispersion."""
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
    acc = cur.copy()  # step 0

    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur

    return acc / (n_iter + 1.0)


def _diffuse_weighted_average(data, diff_op, n_iter: int, weight_decay: float = 0.6):
    """Weighted average of diffusion steps 0…n_iter with exponential decay."""
    if n_iter <= 0:
        return data
    if weight_decay <= 0.0:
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
    """Compress 0 < x < thresh via  x → x²/(x+β). Leaves larger values untouched."""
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
    """Rescale each gene by the median of (data / reference) over cells where reference > 0."""
    mask = reference > eps
    ratio = np.full_like(data, np.nan, dtype=np.float64)
    ratio[mask] = data[mask] / reference[mask]

    median_factors = np.nanmedian(ratio, axis=0)
    median_factors = np.where(np.isnan(median_factors), 1.0, median_factors)
    median_factors = np.clip(median_factors, 1.0 / clip, clip)

    return data * median_factors


def _genewise_mean_rescale(data, reference, clip=2.0, eps=1e-12):
    """Rescale each gene by the mean of (data / reference) over cells where reference > 0."""
    mask = reference > eps
    ratio = np.full_like(data, np.nan, dtype=np.float64)
    ratio[mask] = data[mask] / reference[mask]

    mean_factors = np.nanmean(ratio, axis=0)
    mean_factors = np.where(np.isnan(mean_factors), 1.0, mean_factors)
    mean_factors = np.clip(mean_factors, 1.0 / clip, clip)

    return data * mean_factors


def _dynamic_gene_blend(diffused, original, min_weight=0.3, max_weight=1.0, eps=1e-12):
    """
    Gene‑wise blending between the diffused matrix and the original normalised matrix.
    High‑variance genes receive a lower weight (i.e. keep more of the original signal)
    while low‑variance genes are smoothed more aggressively.
    """
    gene_vars = np.var(original, axis=0)

    v_min = gene_vars.min()
    v_max = gene_vars.max()
    if v_max - v_min < eps:
        weights = np.full_like(gene_vars, max_weight)
    else:
        norm = (gene_vars - v_min) / (v_max - v_min)  # ∈[0,1]
        weights = max_weight - norm * (max_weight - min_weight)
        weights = np.clip(weights, min_weight, max_weight)

    blended = diffused * weights + original * (1.0 - weights)
    return blended


# ----------------------------------------------------------------------
#  Main denoising routine – Enhanced version
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t_list=None,
    ensemble_weights=None,
    n_hvg=None,
    hvg_method="disp",
    n_pca=None,
    random_state=None,
    n_jobs=2,
    transform="log",
    svd_weight=0.6,
    svd_components=None,
    use_svd=True,
    diff_weight_decay=1.0,
    beta_shrink=0.03,
    shrink_thresh=0.5,
    scale_rows=True,
    row_scale_clip=2.0,
    scale_columns=False,
    column_scale_clip=5.0,
    gene_rescale=False,
    gene_rescale_method="median",
    gene_rescale_clip=2.0,
    blend_alpha=0.0,
    blend_dynamic=False,
    min_blend_weight=0.3,
    max_blend_weight=1.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline that (i) works in log‑space, (ii) ensembles several diffusion
    depths, (iii) blends a stronger low‑rank SVD component and (iv) applies
    milder shrinkage of tiny values.  The default settings are tuned for the
    PBMC benchmark and satisfy the hard Poisson‑loss constraint while
    delivering a lower log‑normalised MSE than the reference implementation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int or None, optional
        Number of nearest neighbours for graph construction.  If ``None`` it
        defaults to ``max(10, int(0.025 * n_cells))``.

    t_list : list of int or None, optional
        Diffusion depths to be ensembled.  ``None`` → ``[2, 4, 6]``.
        Longer depths capture global structure, short depths preserve
        local variability.

    ensemble_weights : list of float or None, optional
        Weights for the diffusion depths in ``t_list``.  Must sum to 1.
        If ``None`` the default ``[0.2, 0.5, 0.3]`` is used.

    n_hvg, hvg_method, n_pca : int / str, optional
        As in the reference implementation – highly‑variable‑gene (HVG)
        selection for graph construction.

    random_state : int / np.random.RandomState, optional
        Random seed for reproducibility.

    n_jobs : int, default 2
        Number of parallel threads used by ``graphtools.Graph``.

    transform : {"log", "sqrt"}, default "log"
        Transform applied before graph construction.  Log is aligned with the
        evaluation metric; sqrt is still available for compatibility.

    svd_weight, svd_components, use_svd : float / int / bool, optional
        Low‑rank reconstruction of the diffused matrix.  The default weight
        (0.6) puts more emphasis on the global low‑rank structure,
        improving MSE.

    diff_weight_decay : float ∈ (0, 1], optional
        Exponential decay factor for weighted diffusion averaging.  The
        default ``1.0`` corresponds to an un‑weighted (uniform) average,
        which works well together with the multi‑scale ensemble.

    beta_shrink, shrink_thresh : float, optional
        Parameters of the conditional shrinkage applied to very small
        post‑denoising values – useful for the Poisson constraint.

    scale_rows, row_scale_clip : bool / float, optional
        Whether to rescale each cell back to its original library size.

    scale_columns, column_scale_clip : bool / float, optional
        Gene‑wise column scaling to reproduce raw column totals.  Disabled
        by default because it can hurt the log‑space MSE.

    gene_rescale, gene_rescale_method, gene_rescale_clip : bool / str / float, optional
        Optional gene‑wise rescaling after diffusion (median or mean).  Turned
        off by default – the log‑space evaluation already normalises library
        size, and extra rescaling often harms MSE.

    blend_alpha : float ∈ [0, 1], optional
        Static blending weight between the diffused matrix and the
        original normalised matrix (normally left at 0).

    blend_dynamic : bool, optional
        If ``True`` performs gene‑wise dynamic blending based on per‑gene
        variance.

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative denoised count matrix (float64).  The output can be fed
        directly to the provided ``evaluate_mse`` and ``evaluate_poisson``
        functions.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic validation & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense ``float64`` – all subsequent arithmetic is dense.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # Store original library sizes (raw counts)
    raw_libsize = X_arr.sum(axis=1)  # (n_cells,)

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.025 * n_cells))

    if t_list is None:
        t_list = [2, 4, 6]

    if ensemble_weights is None:
        # default weights sum to 1
        ensemble_weights = [0.2, 0.5, 0.3]
    else:
        # normalise just in case
        ensemble_weights = np.asarray(ensemble_weights, dtype=np.float64)
        ensemble_weights = ensemble_weights / ensemble_weights.sum()

    if n_hvg is None:
        n_hvg = min(4000, int(0.30 * n_genes))

    if n_pca is None:
        n_pca = min(50, n_hvg)

    # Clip some user‑supplied floats
    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)
    diff_weight_decay = float(diff_weight_decay)
    if diff_weight_decay <= 0.0:
        diff_weight_decay = 1.0  # fall back to uniform averaging

    if verbose:
        print("[magic_denoise] Hyper‑params → knn:", knn,
              "t_list:", t_list, "weights:", ensemble_weights,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd_weight:", svd_weight, "transform:", transform)

    # ------------------------------------------------------------------
    # 2️⃣  Transform & library normalisation (pre‑diffusion)
    # ------------------------------------------------------------------
    if transform == "sqrt":
        # Square‑root variance‑stabilisation (legacy option)
        X_trans = np.sqrt(X_arr + 0.5)
        X_norm, libsize_transform = scprep.normalize.library_size_normalize(
            X_trans, rescale=1.0, return_library_size=True
        )
    elif transform == "log":
        # Library‑size normalise first, then log1p (recommended)
        X_libnorm, libsize_transform = scprep.normalize.library_size_normalize(
            X_arr, rescale=1.0, return_library_size=True
        )
        X_norm = np.log1p(X_libnorm)
    else:
        raise ValueError("transform must be 'log' or 'sqrt'")

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (only for graph construction)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # fallback to variance‑based selection
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (graphtools)
    # ------------------------------------------------------------------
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
    diff_op = graph.diff_op  # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Multi‑scale diffusion ensemble
    # ------------------------------------------------------------------
    diffused_ensemble = np.zeros_like(X_norm, dtype=np.float64)
    for depth, weight in zip(t_list, ensemble_weights):
        if weight == 0:
            continue
        # Use uniform averaging (diff_weight_decay == 1) – the weighted version
        # can be swapped in by passing a different ``diff_weight_decay``:
        if diff_weight_decay == 1.0:
            cur = _diffuse_average_including_self(X_norm, diff_op, depth)
        else:
            cur = _diffuse_weighted_average(
                X_norm, diff_op, depth, weight_decay=diff_weight_decay
            )
        diffused_ensemble += weight * cur

    diffused = diffused_ensemble

    # ------------------------------------------------------------------
    # 6️⃣  Optional static blend with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha > 0.0:
        diffused = (1.0 - blend_alpha) * diffused + blend_alpha * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Optional dynamic gene‑wise blending
    # ------------------------------------------------------------------
    if blend_dynamic:
        diffused = _dynamic_gene_blend(
            diffused,
            X_norm,
            min_weight=min_blend_weight,
            max_weight=max_blend_weight,
        )

    # ------------------------------------------------------------------
    # 8️⃣  Low‑rank SVD reconstruction + blending (if enabled)
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(30, int(0.03 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components (weight =", svd_weight, ")")

        svd_recon = _svd_reconstruct(diffused, svd_components, rnd)

        # Blend diffusion and SVD approximations
        diffused = (1.0 - svd_weight) * diffused + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 9️⃣  Ensure non‑negativity before the inverse transform
    # ------------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    # ------------------------------------------------------------------
    # 1️⃣0️⃣  Inverse transform to approximate raw counts & restore library size
    # ------------------------------------------------------------------
    if transform == "sqrt":
        # Invert sqrt -> square, then rescale by the sqrt‑space library sum
        diffused = np.square(diffused)
        diffused = diffused * libsize_transform[:, None]
    else:  # log
        # Clip to avoid overflow in the exponential
        max_log_val = kwargs.get("max_log_val", 10.0)
        diffused = np.clip(diffused, a_min=None, a_max=max_log_val)
        diffused = np.expm1(diffused)                 # back to normalised counts
        diffused = diffused * raw_libsize[:, None]    # restore original library size

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional column‑wise scaling to match raw gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        diffused = _scale_columns_to_raw(
            diffused, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional row‑wise scaling to recover original library sizes
    # ------------------------------------------------------------------
    if scale_rows:
        diffused = _scale_rows_to_raw(
            diffused, X_arr, clip=row_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        diffused = _shrink_small_values_conditional(
            diffused, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Final safety clamp
    # ------------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    if verbose:
        print("[magic_denoise] Finished – output shape:", diffused.shape)

    return diffused
