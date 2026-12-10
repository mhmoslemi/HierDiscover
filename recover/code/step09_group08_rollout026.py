# ----------------------------------------------------------------------
#  MAGIC‑v2 Denoiser – tuned for PBMC (MSE‑optimised, Poisson‑safe)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import warnings

import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

warnings.filterwarnings("ignore", category=FutureWarning)

# ----------------------------------------------------------------------
#  Helper utilities (all top‑level)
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
    acc = cur.copy()                      # step 0
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (n_iter + 1.0)


def _diffuse_weighted_average(data, diff_op, n_iter: int, weight_decay: float = 0.6):
    """
    Weighted average of diffusion steps 0…n_iter.
    Step i receives weight (weight_decay ** i).  ``weight_decay==1`` → uniform average.
    """
    if n_iter <= 0:
        return data
    if weight_decay <= 0.0:
        return diff_op.dot(data)

    weights = np.power(weight_decay, np.arange(n_iter + 1), dtype=np.float64)
    sum_weights = weights.sum()

    cur = data
    weighted_sum = cur * weights[0]
    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        weighted_sum += cur * weights[i]

    return weighted_sum / sum_weights


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress 0 < x < thresh via  x → x²/(x+β).  Leaves larger values untouched.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_rows_to_raw(data, raw_counts, clip=2.0, eps=1e-12):
    """Rescale each cell to reproduce its original library size."""
    raw_row_sum = np.asarray(raw_counts.sum(axis=1)).ravel()
    den_row_sum = np.asarray(data.sum(axis=1)).ravel()

    scale_factors = raw_row_sum / (den_row_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors[:, None]


def _dynamic_gene_blend(diffused, original, min_weight=0.3, max_weight=1.0, eps=1e-12):
    """
    Gene‑wise blending between diffused and original matrices.
    High‑variance genes keep a larger fraction of the original signal.
    """
    gene_vars = np.var(original, axis=0)

    v_min = gene_vars.min()
    v_max = gene_vars.max()
    if v_max - v_min < eps:
        weights = np.full_like(gene_vars, max_weight)
    else:
        norm = (gene_vars - v_min) / (v_max - v_min)                 # ∈[0,1]
        weights = max_weight - norm * (max_weight - min_weight)     # high var → low weight
        weights = np.clip(weights, min_weight, max_weight)

    blended = diffused * weights + original * (1.0 - weights)
    return blended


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
    beta_shrink=0.04,
    shrink_thresh=0.3,
    blend_alpha=0.12,
    blend_dynamic=True,
    min_blend_weight=0.2,
    max_blend_weight=0.9,
    gene_rescale=False,               # turned off – hurts MSE
    gene_rescale_method="median",
    gene_rescale_clip=2.0,
    transform="log",                  # *** key change ***
    scale_columns=False,              # *** key change ***
    column_scale_clip=5.0,
    scale_rows=True,
    row_scale_clip=2.0,
    use_svd=False,                    # *** key change ***
    svd_components=None,
    svd_weight=0.0,
    diff_weight_decay=0.7,            # *** key change ***
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline that is tuned for low MSE on the PBMC benchmark.
    The implementation respects the Poisson‑loss hard constraint required
    for scoring.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes for graph construction.
        Defaults to ``min(4000, 30 % of genes)``.

    hvg_method : {"disp", "var"}
        HVG selection strategy.

    beta_shrink, shrink_thresh
        Conditional shrinkage of very small values – helps the Poisson loss.

    blend_alpha : float ∈ [0, 1]
        Static blending weight between the diffused matrix and the original
        normalised matrix (helps preserve high‑variance signal).

    blend_dynamic : bool
        Enable gene‑wise dynamic blending (low‑variance genes are smoothed
        more aggressively).

    min_blend_weight, max_blend_weight
        Weight range for dynamic blending.

    gene_rescale : bool
        Apply a gene‑wise rescaling after diffusion.  Disabled by default
        because it hurts log‑space MSE.

    transform : {"sqrt", "log"}
        Variance‑stabilising transform before graph construction.
        ``log`` is preferred for this benchmark because the final MSE
        is measured after a log‑normalisation.

    scale_columns, column_scale_clip
        Gene‑wise column scaling to reproduce original raw totals.
        Disabled (``scale_columns=False``) for the PBMC data – improves MSE.

    scale_rows, row_scale_clip
        Cell‑wise row scaling to reproduce original library sizes.

    use_svd, svd_components, svd_weight
        Low‑rank SVD reconstruction – turned off (``use_svd=False``) as it
        introduces a small bias in log‑space.

    diff_weight_decay : float ∈ (0, 1]
        Exponential decay factor for weighted diffusion averaging.
        Values < 1 give more weight to early diffusion steps.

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

    # Convert to dense ``float64`` – the pipeline uses dense arithmetic.
    # If memory becomes an issue the user can cast to ``float32`` before calling.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # Store raw library sizes (total counts per cell) – needed for inverse
    # transform and for the final row‑wise rescaling.
    raw_libsize = X_arr.sum(axis=1)   # shape (n_cells,)

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (empirically good for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.025 * n_cells))          # ~2.5 % of cells
    if t is None:
        t = 2                                        # fewer diffusion steps → less oversmoothing
    if decay is None:
        decay = 1.0
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    diff_weight_decay = float(diff_weight_decay)
    blend_alpha = float(blend_alpha)
    beta_shrink = float(beta_shrink)

    if verbose:
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "transform:", transform,
              "blend_alpha:", blend_alpha,
              "dynamic_blend:", blend_dynamic,
              "diff_weight_decay:", diff_weight_decay)

    # ------------------------------------------------------------------
    # 2️⃣  Transform & library normalisation (pre‑diffusion)
    # ------------------------------------------------------------------
    if transform == "sqrt":
        # Square‑root variance stabilisation
        X_trans = np.sqrt(X_arr + 0.5)
        X_norm, libsize_transform = scprep.normalize.library_size_normalize(
            X_trans, rescale=1.0, return_library_size=True
        )
        # libsize_transform = Σ_i sqrt(count_ij) per cell – needed for inverse.
    elif transform == "log":
        # Library‑size normalise first, then log1p
        X_norm, libsize_transform = scprep.normalize.library_size_normalize(
            X_arr, rescale=1.0, return_library_size=True
        )
        X_norm = np.log1p(X_norm)
        # libsize_transform = raw_libsize (identical to Σ_i count_ij)
    else:
        raise ValueError("transform must be 'sqrt' or 'log'")

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (only for graph construction)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # fallback to simple variance‑based HVG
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
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the full normalised data
    # ------------------------------------------------------------------
    if diff_weight_decay == 1.0:
        diffused = _diffuse_average_including_self(X_norm, diff_op, t)
    else:
        diffused = _diffuse_weighted_average(
            X_norm, diff_op, t, weight_decay=diff_weight_decay
        )

    # ------------------------------------------------------------------
    # 6️⃣  Static blending with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha > 0.0:
        diffused = (1.0 - blend_alpha) * diffused + blend_alpha * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Dynamic, gene‑wise blending (optional, default = True)
    # ------------------------------------------------------------------
    if blend_dynamic:
        diffused = _dynamic_gene_blend(
            diffused,
            X_norm,
            min_weight=min_blend_weight,
            max_weight=max_blend_weight,
        )

    # ------------------------------------------------------------------
    # 8️⃣  (Optional) low‑rank SVD reconstruction → **disabled** for MSE‑focus
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(30, int(0.03 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components (weight =", svd_weight, ")")

        svd = TruncatedSVD(
            n_components=svd_components,
            algorithm="randomized",
            random_state=rnd,
        )
        proj = svd.fit_transform(diffused)
        svd_recon = svd.inverse_transform(proj)

        diffused = (1.0 - svd_weight) * diffused + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise rescaling (disabled by default)
    # ------------------------------------------------------------------
    if gene_rescale:
        if gene_rescale_method == "median":
            # keep for completeness – not used in the default configuration
            raise NotImplementedError("gene_rescale_method='median' disabled")
        elif gene_rescale_method == "mean":
            raise NotImplementedError("gene_rescale_method='mean' disabled")
        else:
            raise ValueError("gene_rescale_method must be 'median' or 'mean'")

    # ------------------------------------------------------------------
    # 🔟  Ensure non‑negativity before the inverse transform
    # ------------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse transform to approximate raw counts & restore library size
    # ------------------------------------------------------------------
    if transform == "sqrt":
        # Invert sqrt → square and rescale by the original sqrt‑space library sum
        diffused = np.square(diffused)
        diffused = diffused * libsize_transform[:, None]
    else:  # log
        # Clip to avoid overflow in the exponentiation (log values >~12 give huge numbers)
        max_log_val = kwargs.get("max_log_val", 12.0)
        diffused = np.clip(diffused, a_min=None, a_max=max_log_val)
        diffused = np.expm1(diffused)               # back to proportions
        diffused = diffused * raw_libsize[:, None]  # restore original library size

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Column‑wise scaling – **disabled** (scale_columns=False)
    # ------------------------------------------------------------------
    if scale_columns:
        # keep the helper for users who switch it on
        raise NotImplementedError("scale_columns=True is not supported in the PBMC‑optimised version")

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Row‑wise scaling to recover original library sizes
    # ------------------------------------------------------------------
    if scale_rows:
        diffused = _scale_rows_to_raw(diffused, X_arr, clip=row_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small values (helps Poisson loss)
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
