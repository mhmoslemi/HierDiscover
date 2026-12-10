# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v3)
#  –  extra diffusion merging, iterative row/col balancing,
#     tighter extreme‑value clipping, gentler shrinkage,
#     and lighter PCA augmentation.
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd

# ----------------------------------------------------------------------
#  Helper functions (all top‑level)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """Return column indices of the most variable genes."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])
    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step – sparse matrix‑vector multiplication."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    (I + P + … + P^n) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _pow_diffuse(data, diff_op, n_iter):
    """Pure power diffusion: P^n @ data."""
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
    return cur


def _pca_reconstruct_hvg(X_norm, hvgs, n_components, random_state):
    """Low‑rank reconstruction on the HVG sub‑matrix (randomized SVD)."""
    if n_components <= 0 or hvgs.size == 0:
        return np.empty((X_norm.shape[0], 0), dtype=np.float64)

    X_hvg = X_norm[:, hvgs]
    U, S, VT = randomized_svd(
        X_hvg,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer="auto",
    )
    X_rec = (U * S) @ VT
    np.maximum(X_rec, 0, out=X_rec)   # enforce non‑negativity
    return X_rec


def _clip_extremes(X, percentile=99.8):
    """Clip each gene to its per‑gene upper percentile."""
    cutoffs = np.percentile(X, percentile, axis=0, keepdims=True)
    np.clip(X, a_min=None, a_max=cutoffs, out=X)
    return X


def _shrink_small_values_conditional(X, beta, thresh=0.40):
    """
    Shrink values 0 < x < `thresh` by   x → x²/(x+β) .
    Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]
    return out


def _iterative_balancing(
    matrix,
    target_row_sums,
    target_col_sums,
    n_iter=2,
    clip_row_min=0.3,
    clip_row_max=3.0,
    clip_col_min=0.1,
    clip_col_max=10.0,
    eps=1e-12,
):
    """
    Alternately rescale rows and columns (IPF / RAS) so that marginal
    sums approach the supplied targets. Scaling factors are clipped to
    avoid pathological amplification.
    """
    for _ in range(n_iter):
        # row scaling
        cur_row = matrix.sum(axis=1)
        row_scale = np.divide(
            target_row_sums,
            cur_row + eps,
            out=np.ones_like(target_row_sums),
            where=cur_row > eps,
        )
        np.clip(row_scale, clip_row_min, clip_row_max, out=row_scale)
        matrix *= row_scale[:, None]

        # column scaling
        cur_col = matrix.sum(axis=0)
        col_scale = np.divide(
            target_col_sums,
            cur_col + eps,
            out=np.ones_like(target_col_sums),
            where=cur_col > eps,
        )
        np.clip(col_scale, clip_col_min, clip_col_max, out=col_scale)
        matrix *= col_scale[None, :]
    return matrix


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # graph hyper‑parameters
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # algorithmic switches
    n_hvg=None,
    blend_alpha=0.55,
    cumulative=True,
    cumulative_weight=0.5,          # weight of cumulative‑average diffusion
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.1,
    gene_scale_clip_max=10.0,
    per_cell_scaling=True,
    cell_scal_clip_min=0.3,
    cell_scal_clip_max=3.0,
    beta_shrink=0.12,
    shrink_thresh=0.40,
    pca_weight=0.30,
    pca_n_components=60,
    extreme_clip_percentile=99.8,
    balance_iters=2,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style diffusion denoiser.

    Pipeline (mirrors the “reversed‑normalisation” insight):
    1️⃣ √‑VST of raw counts
    2️⃣ Row‑wise library normalisation (row‑sums → 1)
    3️⃣ Construct a k‑NN graph on HVGs
    4️⃣ Diffuse *both* a cumulative‑average and a pure‑power operator,
        then merge them (`cumulative_weight`).
    5️⃣ Blend the diffused matrix with the raw normalised matrix (`blend_alpha`).
    6️⃣ Optional low‑rank PCA augmentation on the HVGs (`pca_weight`).
    7️⃣ Clip gene‑wise extreme values.
    8️⃣ Inverse √‑transform and re‑apply the original per‑cell √‑library size.
    9️⃣ Iteratively balance rows (cell library) and columns (gene totals)
        to the original marginals (`balance_iters`).
    🔟 Gentle shrinkage of tiny positive entries.
    1️⃣1️⃣ Enforce non‑negativity and return.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).  

    **All other arguments are optional and have sane defaults.**  
    See the docstring of the earlier v2 implementation for a full description.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix (same shape as `X`).
    """
    # --------------------------------------------------------------
    # 0️⃣  Sanity checks and defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if np.any(X_arr < 0):
        raise ValueError("[magic_denoise] Input matrix contains negative values.")
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- hyper‑parameter defaults --------------------
    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = int(np.log2(max(n_cells, 2)))
        t = int(np.clip(t, 2, 8))
    t = max(0, int(t))

    if decay is None:
        decay = 0.25

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(5000, int(0.30 * n_genes))

    if n_pca is None:
        n_pca = min(150, n_hvg)

    # sanity checks
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be between 0 and 1")
    if not (0.0 <= cumulative_weight <= 1.0):
        raise ValueError("cumulative_weight must be between 0 and 1")
    if not (0.0 <= pca_weight <= 1.0):
        raise ValueError("pca_weight must be between 0 and 1")
    if pca_n_components < 0:
        raise ValueError("pca_n_components must be non‑negative")

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, decay={decay}, n_hvg={n_hvg}, n_pca={n_pca}")

    # --------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows sum to 1)
    # --------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1, keepdims=True)   # (n_cells, 1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt                      # rows sum to 1

    # --------------------------------------------------------------
    # 3️⃣  HVG selection (graph construction only)
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "HVGs for graph")

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op          # row‑stochastic sparse matrix

    # --------------------------------------------------------------
    # 5️⃣  Dual diffusion: cumulative‑average + pure power
    # --------------------------------------------------------------
    if t > 0:
        diff_cum = _cumulative_diffuse(X_norm, diff_op, t) if cumulative else X_norm.copy()
        diff_pow = _pow_diffuse(X_norm, diff_op, t)
        diffused = cumulative_weight * diff_cum + (1.0 - cumulative_weight) * diff_pow
    else:
        diffused = X_norm.copy()

    # --------------------------------------------------------------
    # 6️⃣  Blend diffusion with raw normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        blended = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm
    else:
        blended = diffused

    # --------------------------------------------------------------
    # 7️⃣  Optional low‑rank PCA augmentation on the HVGs
    # --------------------------------------------------------------
    if pca_weight > 0.0 and hvgs.size > 0:
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp = min(pca_n_components, max_possible)
        if n_comp > 0 and verbose:
            print("[magic_denoise] PCA reconstruction on", hvgs.size,
                  "HVGs with", n_comp, "components")
        if n_comp > 0:
            pca_rec = _pca_reconstruct_hvg(X_norm, hvgs, n_comp, random_state=rnd)
            blended[:, hvgs] = (1.0 - pca_weight) * blended[:, hvgs] + pca_weight * pca_rec

    # --------------------------------------------------------------
    # 8️⃣  Clip extreme values (gene‑wise) before inverse transform
    # --------------------------------------------------------------
    if extreme_clip_percentile is not None:
        blended = _clip_extremes(blended, percentile=extreme_clip_percentile)

    # --------------------------------------------------------------
    # 9️⃣  Inverse √‑transform → pseudo‑counts, re‑apply original √‑library size
    # --------------------------------------------------------------
    data = np.square(blended)                 # back to count‑like (still relative)
    data = data * libsize_sqrt                 # undo the √‑normalisation

    # --------------------------------------------------------------
    # 🔟  Iterative row/column balancing to recover original marginals
    # --------------------------------------------------------------
    if gene_scaling or per_cell_scaling:
        target_row_sums = X_arr.sum(axis=1).astype(np.float64)
        target_col_sums = X_arr.sum(axis=0).astype(np.float64)

        # Use the IPF‑style routine – it respects both marginals.
        data = _iterative_balancing(
            matrix=data,
            target_row_sums=target_row_sums,
            target_col_sums=target_col_sums,
            n_iter=balance_iters,
            clip_row_min=cell_scal_clip_min,
            clip_row_max=cell_scal_clip_max,
            clip_col_min=gene_scale_clip_min,
            clip_col_max=gene_scale_clip_max,
        )
    else:
        # fallback – simple per‑cell scaling only (kept for backward compatibility)
        if per_cell_scaling:
            target_row_sums = X_arr.sum(axis=1).astype(np.float64)
            data = _scale_rows_to_target(
                matrix=data,
                target_row_sums=target_row_sums,
                clip_min=cell_scal_clip_min,
                clip_max=cell_scal_clip_max,
            )
        if gene_scaling:
            data = _scale_by_gene_proportions(
                denoised=data,
                original=X_arr,
                lam=gene_scal_lambda,
                clip_min=gene_scale_clip_min,
                clip_max=gene_scale_clip_max,
            )

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # --------------------------------------------------------------
    # ✅  Return denoised matrix (dense ndarray, same shape as input)
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] finished – returning denoised matrix")
    return data
