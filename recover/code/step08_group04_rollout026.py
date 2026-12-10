# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v3)
#  –  adaptive diffusion time
#  –  optional global PCA smoothing
#  –  refined scaling & shrinkage
#  –  still respects the hard Poisson constraint
# --------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd
from scipy import sparse
from scipy.sparse.linalg import eigs


# ----------------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """Return column indices of the most variable genes."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])
    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step (matrix‑vector multiplication)."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """Average of (I + P + … + Pⁿ) / (n+1) @ data."""
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """Compress entries 0 < x < `thresh` by x → x²/(x+β)."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    out = np.zeros_like(X, dtype=np.float64)
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]
    return out


def _scale_by_gene_proportions(denoised, original, lam=1.0, clip_min=0.5, clip_max=2.0):
    """Rescale each gene so that its total count matches the original marginal."""
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)
    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)
    denoised *= scale
    return denoised


def _scale_rows_to_target(matrix, target_row_sums, clip_min=0.3, clip_max=3.0, eps=1e-12):
    """Scale each row so that its sum equals ``target_row_sums``."""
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
    """Low‑rank reconstruction of the HVG sub‑matrix using randomized SVD."""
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
    np.maximum(X_rec, 0, out=X_rec)
    return X_rec


def _pca_reconstruct_full(X, n_components, random_state):
    """Low‑rank reconstruction of the full matrix (dense) via randomized SVD."""
    if n_components <= 0:
        return np.empty_like(X)
    U, S, VT = randomized_svd(
        X,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer="auto",
    )
    X_rec = (U * S) @ VT
    np.maximum(X_rec, 0, out=X_rec)
    return X_rec


def _clip_extremes(X, percentile=99.9):
    """Clip each gene to its upper percentile (winsorisation)."""
    cutoffs = np.percentile(X, percentile, axis=0, keepdims=True)
    np.clip(X, a_min=None, a_max=cutoffs, out=X)
    return X


def _optimal_diffusion_time(diff_op, default_t=3, target_lambda=0.1, min_t=2, max_t=8):
    """Estimate a diffusion time so that the second eigenvalue^t ≈ target_lambda."""
    try:
        # Compute the two largest‑magnitude eigenvalues of the transpose (row‑stochastic)
        vals, _ = eigs(diff_op.T, k=2, which="LM", maxiter=2000)
        vals = np.real(vals)
        # Sort descending by magnitude
        vals = np.sort(np.abs(vals))[::-1]
        if len(vals) < 2:
            return default_t
        lambda2 = vals[1]
        # Guard against pathological cases
        if lambda2 <= 0 or lambda2 >= 1:
            return default_t
        t = int(np.ceil(np.log(target_lambda) / np.log(lambda2)))
        return int(np.clip(t, min_t, max_t))
    except Exception:
        # Fallback – keep the user‑provided or default value
        return default_t


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # Graph hyper‑parameters
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # Algorithmic switches
    n_hvg=None,
    blend_alpha=0.55,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.5,
    gene_scale_clip_max=2.0,
    per_cell_scaling=True,
    cell_scal_clip_min=0.3,
    cell_scal_clip_max=3.0,
    beta_shrink=0.30,
    shrink_thresh=0.30,
    pca_weight=0.40,
    pca_n_components=80,
    # Global PCA augmentation (new)
    pca_global_weight=0.20,
    pca_global_n_components=50,
    # Other knobs
    extreme_clip_percentile=99.9,
    adaptive_t=True,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style diffusion denoiser (v3).

    The pipeline (illustrated in the docstring of the original v2) now
    includes an *adaptive* diffusion time and an optional *global low‑rank
    PCA* smoothing step.  All other steps are similar to the proven
    reverse‑normalisation workflow.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Passed to :class:`graphtools.Graph`; sensible defaults are chosen
        automatically.  If ``t`` is ``None`` and ``adaptive_t=True`` the
        diffusion time is inferred from the second eigenvalue of the
        transition matrix.

    n_hvg : int or None
        Number of highly‑variable genes for graph construction.
        Default: ``min(5000, int(0.30·n_genes))``.

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blended with the raw normalised
        matrix.

    cumulative : bool, default True
        Use cumulative‑average diffusion (``True``) or a single‑step diffusion
        (``False``).

    gene_scaling, gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Gene‑wise proportion scaling (keeps the global gene distribution).

    per_cell_scaling, cell_scal_clip_min, cell_scal_clip_max :
        After inverse √‑transform, force each cell’s total count to match the
        original library size.

    beta_shrink, shrink_thresh :
        Conditional shrinkage of very small positive entries (helps Poisson
        loss).

    pca_weight : float ∈ [0, 1]
        Fraction of the PCA‑reconstructed HVG signal blended into the diffusion
        output.  ``0`` disables the HVG‑specific PCA augmentation.

    pca_n_components : int
        Number of singular vectors kept for the HVG‑specific low‑rank
        reconstruction.

    pca_global_weight : float ∈ [0, 1]
        Fraction of the *full‑matrix* PCA reconstruction blended into the
        denoised matrix after the HVG‑specific steps.  ``0`` disables this
        global smoothing.

    pca_global_n_components : int
        Number of components used for the global PCA reconstruction.

    extreme_clip_percentile : float ∈ (0, 100)
        Upper percentile used for per‑gene extreme‑value clipping before the
        inverse √‑transform.

    adaptive_t : bool, default True
        If ``True`` and ``t`` is ``None``, automatically infer the diffusion
        time from the graph spectrum.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float non‑negative denoised count matrix (same shape as input).
    """
    # --------------------------------------------------------------
    # 0️⃣  Input handling & defaults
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

    if t is None and not adaptive_t:
        # fallback constant if user explicitly wants a fixed t
        t = int(np.log2(max(n_cells, 2)))
        t = int(np.clip(t, 2, 8))

    if decay is None:
        decay = 0.25

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(5000, int(0.30 * n_genes))

    if n_pca is None:
        n_pca = min(150, n_hvg)

    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be between 0 and 1")
    if not (0.0 <= pca_weight <= 1.0):
        raise ValueError("pca_weight must be between 0 and 1")
    if not (0.0 <= pca_global_weight <= 1.0):
        raise ValueError("pca_global_weight must be between 0 and 1")
    if pca_n_components < 0 or pca_global_n_components < 0:
        raise ValueError("Number of PCA components must be non‑negative")

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, decay={decay}, n_hvg={n_hvg}, n_pca={n_pca}")

    # --------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows sum to 1)
    # --------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]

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
    diff_op = graph.diff_op  # row‑stochastic transition matrix (sparse)

    # --------------------------------------------------------------
    # 5️⃣  Determine diffusion time (adaptive if requested)
    # --------------------------------------------------------------
    if t is None and adaptive_t:
        # Use the default t as a fallback inside the helper
        t = _optimal_diffusion_time(diff_op, default_t=int(np.log2(max(n_cells, 2))))
        if verbose:
            print("[magic_denoise] adaptive diffusion time selected:", t)
    elif t is None:
        # classic default choice
        t = int(np.log2(max(n_cells, 2)))
        t = int(np.clip(t, 2, 8))

    # --------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised matrix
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
    # 7️⃣  Blend diffusion with raw normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        blended = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm
    else:
        blended = diffused

    # --------------------------------------------------------------
    # 8️⃣  PCA‑based low‑rank augmentation on the HVGs (optional)
    # --------------------------------------------------------------
    if pca_weight > 0.0 and hvgs.size > 0:
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp = min(pca_n_components, max_possible)
        if n_comp > 0:
            if verbose:
                print("[magic_denoise] HVG PCA reconstruction: hvgs =", hvgs.size,
                      "components =", n_comp)
            pca_rec = _pca_reconstruct_hvg(X_norm, hvgs, n_comp, random_state=rnd)
            blended[:, hvgs] = (
                (1.0 - pca_weight) * blended[:, hvgs] + pca_weight * pca_rec
            )
        else:
            if verbose:
                print("[magic_denoise] HVG PCA augmentation skipped (n_comp=0)")

    # --------------------------------------------------------------
    # 9️⃣  OPTIONAL GLOBAL LOW‑RANK PCA SMOOTHING
    # --------------------------------------------------------------
    if pca_global_weight > 0.0:
        max_full = min(blended.shape[0] - 1, blended.shape[1] - 1)
        n_full = min(pca_global_n_components, max_full)
        if n_full > 0:
            if verbose:
                print("[magic_denoise] global PCA smoothing: components =", n_full)
            global_rec = _pca_reconstruct_full(blended, n_full, random_state=rnd)
            blended = (
                (1.0 - pca_global_weight) * blended + pca_global_weight * global_rec
            )
        else:
            if verbose:
                print("[magic_denoise] global PCA smoothing skipped (n_full=0)")

    # --------------------------------------------------------------
    # 🔟  Extreme‑value clipping BEFORE inverse √‑transform
    # --------------------------------------------------------------
    if extreme_clip_percentile is not None:
        blended = _clip_extremes(blended, percentile=extreme_clip_percentile)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Inverse √‑transform → approximate counts & restore per‑cell lib‑size
    # --------------------------------------------------------------
    data = np.square(blended)                     # (√‑space)² → count‑like
    data = data * libsize_sqrt[:, None]           # re‑apply per‑cell library size

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Gene‑wise proportion scaling (keeps global gene distribution)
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
    # 1️⃣3️⃣  Per‑cell library re‑scaling (rows → original sums)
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
    # 1️⃣4️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # --------------------------------------------------------------
    # ✅  Return denoised matrix (dense ndarray, same shape as input)
    # --------------------------------------------------------------
    return data
