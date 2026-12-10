# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (v3) – low MSE, Poisson‑safe
#  --------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd
from scipy import sparse

# --------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """
    Return column indices of the most variable genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (√‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep. ``None`` or a non‑positive value returns all.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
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
    clip_min=0.5,
    clip_max=2.0,
):
    """
    Rescale each gene so that its total count matches the original marginal.
    A pseudo‑count ``lam`` stabilises division by zero.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix that will be modified in‑place.
    original : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix.
    lam : float, optional (default = 1.0)
        Pseudo‑count added to both numerator and denominator.
    clip_min, clip_max : float, optional
        Bounds applied to the per‑gene scaling factors before they are used.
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
    clip_min=0.5,
    clip_max=2.0,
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


def _pca_reconstruct_full(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of the whole normalised matrix using randomized
    SVD.  Returns a dense non‑negative matrix of the same shape as ``X_norm``.
    """
    if n_components <= 0:
        return np.empty_like(X_norm)

    U, S, VT = randomized_svd(
        X_norm,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer="auto",
    )
    X_rec = (U * S) @ VT
    np.maximum(X_rec, 0, out=X_rec)
    return X_rec


def _clip_extremes(X, percentile=99.5):
    """
    Clip each gene to its upper ``percentile`` (computed per‑gene).
    This removes a few extreme outliers that otherwise dominate MSE.
    """
    cutoffs = np.percentile(X, percentile, axis=0, keepdims=True)
    np.clip(X, a_min=None, a_max=cutoffs, out=X)
    return X


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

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
    blend_alpha=0.5,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.5,
    gene_scale_clip_max=2.0,
    per_cell_scaling=True,
    cell_scal_clip_min=0.5,
    cell_scal_clip_max=2.0,
    beta_shrink=0.15,
    shrink_thresh=0.20,
    pca_hvg_weight=0.40,
    pca_hvg_n_components=80,
    pca_full_weight=0.20,
    pca_full_n_components=30,
    extreme_clip_percentile=99.5,
    vst_offset=3/8,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style diffusion denoiser (v3).

    The pipeline follows the proven “reverse‑normalisation” order:
    1. Freeman‑Tukey VST (`sqrt(count + 3/8)`) – variance stabilisation
    2. Library‑size normalisation in VST space
    3. Diffusion on a K‑NN graph built from HVGs
    4. Optional low‑rank PCA augmentations (HVG‑only and full‑matrix)
    5. Inverse VST + per‑cell library‑size restoration
    6. Mild gene‑wise proportion scaling
    7. Per‑cell scaling to original library sizes
    8. Conditional shrinkage of tiny positive entries (helps Poisson loss)
    9. Non‑negativity enforcement and return

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Passed to :class:`graphtools.Graph`. Reasonable defaults are chosen.
        *knn* defaults to ``max(15, int(0.03·n_cells))``.
        *t* defaults to ``3`` (cumulative diffusion steps).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        Default: ``min(5000, int(0.30·n_genes))``.

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blended with the raw normalised
        matrix (`0` → raw only, `1` → fully diffused).

    cumulative : bool, default True
        Use cumulative‑average diffusion (`True`) or a single‑step diffusion
        (`False`).

    gene_scaling, gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Gene‑wise proportion scaling (keeps the global gene distribution).

    per_cell_scaling, cell_scal_clip_min, cell_scal_clip_max :
        After inverse VST, force each cell’s total count to equal the original
        library size.

    beta_shrink, shrink_thresh :
        Conditional shrinkage of very small positive entries (helps Poisson loss).

    pca_hvg_weight : float ∈ [0,1]
        Fraction of the HVG‑PCA‑reconstructed signal blended into the
        diffusion output. ``0`` disables it.

    pca_hvg_n_components : int
        Number of singular vectors kept for the low‑rank HVG reconstruction.

    pca_full_weight : float ∈ [0,1]
        Fraction of the *full‑matrix* PCA‑reconstructed signal blended in.
        ``0`` disables it.

    pca_full_n_components : int
        Number of components for the full‑matrix PCA reconstruction.

    extreme_clip_percentile : float ∈ (0,100)
        Upper percentile used for per‑gene extreme‑value clipping before the
        inverse VST.

    vst_offset : float, default 3/8
        Offset used in the variance‑stabilising square‑root transform.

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
        knn = max(15, int(0.03 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 3  # well‑tested for PBMC‑scale data
    t = max(0, int(t))

    if decay is None:
        decay = 0.25

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(5000, int(0.30 * n_genes))

    if n_pca is None:
        n_pca = min(150, n_hvg)

    # sanity checks for blending / weighting
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be between 0 and 1")
    if not (0.0 <= pca_hvg_weight <= 1.0):
        raise ValueError("pca_hvg_weight must be between 0 and 1")
    if not (0.0 <= pca_full_weight <= 1.0):
        raise ValueError("pca_full_weight must be between 0 and 1")
    if pca_hvg_n_components < 0 or pca_full_n_components < 0:
        raise ValueError("PCA component counts must be non‑negative")

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, decay={decay}, n_hvg={n_hvg}, n_pca={n_pca}")

    # --------------------------------------------------------------
    # 1️⃣  VST (Freeman‑Tukey) transformation
    # --------------------------------------------------------------
    X_vst = np.sqrt(X_arr + vst_offset)

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in VST space (rows sum to 1)
    # --------------------------------------------------------------
    libsize_vst = X_vst.sum(axis=1)
    libsize_vst[libsize_vst == 0] = 1.0
    X_norm = X_vst / libsize_vst[:, None]

    # --------------------------------------------------------------
    # 3️⃣  HVG selection (graph construction only)
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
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
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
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
    # 7️⃣  Low‑rank PCA augmentations
    # --------------------------------------------------------------
    # 7a – HVG‑only PCA
    if pca_hvg_weight > 0.0 and hvgs.size > 0:
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp = min(pca_hvg_n_components, max_possible)
        if n_comp > 0:
            if verbose:
                print("[magic_denoise] HVG‑PCA reconstruction:",
                      f"{hvgs.size} HVGs, {n_comp} comps")
            pca_hvg_rec = _pca_reconstruct_hvg(X_norm, hvgs, n_comp, rnd)
            blended[:, hvgs] = (
                (1.0 - pca_hvg_weight) * blended[:, hvgs] + pca_hvg_weight * pca_hvg_rec
            )
        else:
            if verbose:
                print("[magic_denoise] HVG‑PCA skipped (n_comp=0)")

    # 7b – Full‑matrix PCA (captures global structure)
    if pca_full_weight > 0.0:
        max_possible_full = min(blended.shape[0] - 1, blended.shape[1] - 1)
        n_comp_full = min(pca_full_n_components, max_possible_full)
        if n_comp_full > 0:
            if verbose:
                print("[magic_denoise] Full‑matrix PCA reconstruction:",
                      f"{n_comp_full} components")
            pca_full_rec = _pca_reconstruct_full(X_norm, n_comp_full, rnd)
            blended = (
                (1.0 - pca_full_weight) * blended + pca_full_weight * pca_full_rec
            )
        else:
            if verbose:
                print("[magic_denoise] Full‑matrix PCA skipped (n_comp=0)")

    # --------------------------------------------------------------
    # 8️⃣  Extreme‑value clipping (pre‑inverse VST)
    # --------------------------------------------------------------
    if extreme_clip_percentile is not None:
        blended = _clip_extremes(blended, percentile=extreme_clip_percentile)

    # --------------------------------------------------------------
    # 9️⃣  Inverse VST → (approx.) counts and restore per‑cell library size
    # --------------------------------------------------------------
    # Square back to VST space, then re‑apply per‑cell library size.
    data = np.square(blended)                     # (√‑space)² → VST‑like
    data = data * libsize_vst[:, None]           # re‑apply per‑cell library size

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
