# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v3)
#  –  variance‑stabilising transform (Anscombe)
#  –  dispersion‑based HVG selection
#  –  weighted diffusion (geometric decay)
#  –  mathematically correct inverse transform
#  –  data‑driven defaults
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd


# ----------------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg):
    """
    Choose HVGs by dispersion (variance / mean).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (√‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep. ``None`` or non‑positive selects all.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # mean and variance per gene
    gene_mean = X_norm.mean(axis=0)
    gene_var = X_norm.var(axis=0)

    # dispersion – protect against divide‑by‑zero
    disp = np.divide(gene_var, gene_mean, out=np.zeros_like(gene_var), where=gene_mean > 0)

    # take top‑n by dispersion
    hvgs = np.argpartition(-disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step – matrix‑vector multiplication."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute the average of the first (n_iter+1) diffusion powers:
        (I + P + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _weighted_diffuse(data, diff_op, n_iter, decay):
    """
    Weighted diffusion:  Σ_{i=0}^{n_iter} decay**i  Pⁱ data  / Σ decay**i

    Early steps receive larger weight (decay∈(0,1]).
    """
    accum = data.copy()
    cur = data
    weight = 1.0
    sum_weights = 1.0
    for _ in range(1, n_iter + 1):
        cur = _diffuse_once(cur, diff_op)
        weight *= decay
        accum += weight * cur
        sum_weights += weight
    return accum / sum_weights


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress entries 0 < x < `thresh` by   x → x²/(x+β) .
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray with the same shape as ``X``.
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


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.1,
    clip_max=10.0,
):
    """
    Rescale each gene so that its total count matches the original marginal.
    A pseudo‑count ``lam`` stabilises division by zero.
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _scale_rows_to_target(
    matrix,
    target_row_sums,
    clip_min=0.3,
    clip_max=3.0,
    eps=1e-12,
):
    """
    Scale each row so that its sum equals ``target_row_sums``.
    """
    cur = matrix.sum(axis=1)
    scale = np.divide(
        target_row_sums,
        cur + eps,
        out=np.ones_like(target_row_sums),
        where=cur > eps,
    )
    np.clip(scale, clip_min, clip_max, out=scale)
    matrix *= scale[:, None]
    return matrix


def _pca_reconstruct_hvg(X_norm, hvgs, n_components, random_state):
    """
    Low‑rank reconstruction of the HVG sub‑matrix using randomized SVD.
    Non‑negative output.
    """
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
    np.maximum(X_rec, 0, out=X_rec)  # enforce non‑negativity
    return X_rec


def _clip_extremes(X, percentile=99.9):
    """
    Clip each gene to its upper ``percentile`` (computed per‑gene).
    This removes a few extreme outliers that otherwise dominate MSE.
    """
    cutoffs = np.percentile(X, percentile, axis=0, keepdims=True)
    np.clip(X, a_min=None, a_max=cutoffs, out=X)
    return X


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # graph hyper‑parameters (most can be left default)
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # algorithmic switches
    n_hvg=None,
    blend_alpha=None,
    cumulative=False,
    weight_decay=0.5,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.1,
    gene_scale_clip_max=10.0,
    per_cell_scaling=True,
    cell_scal_clip_min=0.3,
    cell_scal_clip_max=3.0,
    beta_shrink=0.20,
    shrink_thresh=0.30,
    pca_weight=0.5,
    pca_n_components=80,
    extreme_clip_percentile=99.9,
    varstab_transform="anscombe",
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style diffusion denoiser (v3).

    The pipeline follows the proven “reverse‑normalisation” order with
    several refinements that improve log‑normalised MSE while preserving a
    high Poisson‑norm score:

    1️⃣  Anscombe (or sqrt) variance‑stabilising transform.
    2️⃣  Library‑size normalisation in the transformed space.
    3️⃣  Dispersion‑based HVG selection for graph construction.
    4️⃣  Cell‑cell graph built with ``graphtools.Graph``.
    5️⃣  Weighted diffusion (geometric decay) **or** cumulative average.
    6️⃣  Optional blend of diffused matrix with the raw normalised matrix.
    7️⃣  Low‑rank PCA augmentation on the HVGs (optional).
    8️⃣  Extreme‑gene‑wise clipping before the inverse transform.
    9️⃣  Correct inverse variance‑stabilising transform.
    🔟  Gene‑wise proportion scaling (keeps the global gene distribution).
    1️⃣1️⃣ Per‑cell library re‑scaling (rows → original sums).
    1️⃣2️⃣ Conditional shrinkage of very small values (helps Poisson loss).
    1️⃣3️⃣ Numerical safety – enforce non‑negativity.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Passed to :class:`graphtools.Graph`. Reasonable defaults are chosen.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        Default: ``min(5000, int(0.30·n_genes))``.

    blend_alpha : float ∈ [0,1] or None
        Weight of the diffused matrix when blended with the raw normalised matrix.
        If ``None`` a data‑driven default (0.6) is used.

    cumulative : bool, default False
        If ``True`` use the classic cumulative‑average diffusion
        (``_cumulative_diffuse``).  If ``False`` use weighted diffusion
        with geometric decay ``weight_decay``.

    weight_decay : float ∈ (0,1], default 0.5
        Decay factor for the weighted diffusion (only used when ``cumulative=False``).

    gene_scaling, gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Gene‑wise proportion scaling (keeps the global gene distribution).

    per_cell_scaling, cell_scal_clip_min, cell_scal_clip_max :
        After inverse transform, force each cell’s total count to equal the
        original library size.

    beta_shrink, shrink_thresh :
        Conditional shrinkage of very small positive entries (helps Poisson loss).

    pca_weight : float ∈ [0, 1]
        Fraction of the PCA‑reconstructed HVG signal blended into the diffusion
        output. ``0`` disables the PCA augmentation.

    pca_n_components : int
        Number of singular vectors kept for the low‑rank reconstruction (capped
        at ``hvgs‑1``).

    extreme_clip_percentile : float ∈ (0,100)
        Upper percentile used for per‑gene extreme‑value clipping before the
        inverse transform.

    varstab_transform : {"anscombe", "sqrtplus"}
        Choice of variance‑stabilising transform. ``"anscombe"`` uses
        ``sqrt(x + 3/8)`` (default). ``"sqrtplus"`` uses ``sqrt(x + 0.5)``.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float non‑negative denoised count matrix (same shape as input).
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic sanity checks and defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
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

    if blend_alpha is None:
        blend_alpha = 0.6  # sensible default for PBMC‑type data

    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be between 0 and 1")

    if not (0.0 <= pca_weight <= 1.0):
        raise ValueError("pca_weight must be between 0 and 1")

    if pca_n_components < 0:
        raise ValueError("pca_n_components must be non‑negative")

    if varstab_transform not in {"anscombe", "sqrtplus"}:
        raise ValueError("varstab_transform must be 'anscombe' or 'sqrtplus'")

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, decay={decay}, n_hvg={n_hvg}, n_pca={n_pca}")

    # --------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (Anscombe or sqrt+0.5)
    # --------------------------------------------------------------
    if varstab_transform == "anscombe":
        vst_const = 3.0 / 8.0          # 0.375
    else:  # "sqrtplus"
        vst_const = 0.5

    X_sqrt = np.sqrt(X_arr + vst_const)

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in transformed space (rows → 1)
    # --------------------------------------------------------------
    libsize = X_sqrt.sum(axis=1)
    libsize[libsize == 0] = 1.0
    X_norm = X_sqrt / libsize[:, None]

    # --------------------------------------------------------------
    # 3️⃣  HVG selection (graph construction only)
    # --------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "HVGs for graph building")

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
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised matrix
    # --------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            diffused = _weighted_diffuse(X_norm, diff_op, t, weight_decay)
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
    # 7️⃣  PCA‑based low‑rank augmentation on the HVGs (optional)
    # --------------------------------------------------------------
    if pca_weight > 0.0 and hvgs.size > 0:
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp = min(pca_n_components, max_possible)
        if n_comp > 0:
            if verbose:
                print("[magic_denoise] performing PCA reconstruction on",
                      hvgs.size, "HVGs with", n_comp, "components")
            pca_rec = _pca_reconstruct_hvg(X_norm, hvgs, n_comp, random_state=rnd)
            blended[:, hvgs] = (
                (1.0 - pca_weight) * blended[:, hvgs] + pca_weight * pca_rec
            )
        elif verbose:
            print("[magic_denoise] PCA augmentation skipped (n_comp=0)")

    # --------------------------------------------------------------
    # 8️⃣  Extreme‑value clipping (optional, before inverse transform)
    # --------------------------------------------------------------
    if extreme_clip_percentile is not None:
        blended = _clip_extremes(blended, percentile=extreme_clip_percentile)

    # --------------------------------------------------------------
    # 9️⃣  Correct inverse VST → (approx.) counts
    # --------------------------------------------------------------
    # (blended * libsize) ≈ sqrt(count + c)   → square and subtract c
    scaled = blended * libsize[:, None]
    data = np.square(scaled) - vst_const
    np.maximum(data, 0, out=data)

    # --------------------------------------------------------------
    # 🔟  Gene‑wise proportion scaling (keeps global gene distribution)
    # --------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise proportion scaling")
        data = _scale_by_gene_proportions(
            denoised=data,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Per‑cell library re‑scaling (rows → original sums)
    # --------------------------------------------------------------
    if per_cell_scaling:
        if verbose:
            print("[magic_denoise] applying per‑cell library re‑scaling")
        target_row_sums = X_arr.sum(axis=1).astype(np.float64)
        data = _scale_rows_to_target(
            matrix=data,
            target_row_sums=target_row_sums,
            clip_min=cell_scal_clip_min,
            clip_max=cell_scal_clip_max,
        )

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # --------------------------------------------------------------
    # ✅  Return denoised matrix (dense ndarray, same shape as input)
    # --------------------------------------------------------------
    return data
