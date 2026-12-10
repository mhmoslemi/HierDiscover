# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser – v3
#  (optimised for lower MSE while keeping Poisson‑norm ≥ 0.97)
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd
from scipy import sparse
from scipy.sparse.linalg import eigsh

# ----------------------------------------------------------------------
# Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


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

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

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


def _clip_extremes(X, percentile=99.7):
    """
    Clip each gene to its upper ``percentile`` (computed per‑gene).
    This removes a handful of extreme outliers that otherwise dominate MSE.
    """
    cutoffs = np.percentile(X, percentile, axis=0, keepdims=True)
    np.clip(X, a_min=None, a_max=cutoffs, out=X)
    return X


def _estimate_optimal_t(diff_op, max_t=8, min_t=2, epsilon=0.05):
    """
    Estimate a diffusion time `t` from the second eigenvalue of the
    transition matrix.  The goal is to find the smallest integer `t`
    such that λ₂^t ≤ ε, then clamp to ``[min_t, max_t]``.
    """
    # diff_op is a row‑stochastic sparse matrix.
    try:
        # Compute the two largest eigenvalues (in magnitude).
        # ``which='LM'`` finds the largest algebraic values.
        vals = eigsh(diff_op, k=2, which="LM", return_eigenvectors=False, tol=1e-3)
        # Ensure descending order.
        vals = np.sort(np.abs(vals))[::-1]
        lambda2 = vals[1] if vals.shape[0] > 1 else 0.0
        if 0 < lambda2 < 1:
            t_est = int(np.ceil(np.log(epsilon) / np.log(lambda2)))
        else:
            t_est = min_t
    except Exception:  # pragma: no cover – fallback in pathological cases
        t_est = min_t

    t_est = max(min_t, min(max_t, t_est))
    return t_est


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
    blend_alpha=0.70,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.5,
    gene_scale_clip_max=2.0,
    per_cell_scaling=True,
    cell_scal_clip_min=0.5,
    cell_scal_clip_max=2.0,
    beta_shrink=0.15,
    shrink_thresh=0.30,
    pca_weight=0.60,
    pca_n_components=None,  # if None – choose from explained variance
    extreme_clip_percentile=99.7,
    final_knn_smoothing=False,
    final_smooth_weight=0.08,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style diffusion denoiser (v3).

    The pipeline follows the proven **reverse‑normalisation** order:
    1️⃣  √‑variance‑stabilising transform
    2️⃣  library‑size normalisation (row‑sums = 1)
    3️⃣  build a cell‑cell graph on highly‑variable genes
    4️⃣  diffusion (cumulative average or single‑step)
    5️⃣  blend raw and diffused matrices
    6️⃣  optional low‑rank PCA augmentation on HVGs
    7️⃣  extreme‑value clipping **before** squaring
    8️⃣  inverse √‑transform → count‑like space
    9️⃣  gene‑wise proportion scaling
    🔟  per‑cell library re‑scaling
    1️⃣1️⃣  shrink tiny positive values (helps Poisson loss)
    1️⃣2️⃣  optional very light k‑NN smoothing of the final matrix
    1️⃣3️⃣  enforce non‑negativity and return.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Passed to :class:`graphtools.Graph`. Reasonable defaults are chosen.
        *knn* defaults to ``max(10, int(0.015·n_cells))``.
        *t* defaults to an eigenvalue‑based estimate (clamped 2‒8).

    n_hvg : int or None
        Number of HVGs used for graph construction.
        Default: ``min(5000, int(0.30·n_genes))``.

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blended with the raw normalised matrix.
        Larger values give more smoothing.

    cumulative : bool, default True
        Use cumulative‑average diffusion (`True`) or a single‑step diffusion (`False`).

    gene_scaling, gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Gene‑wise proportion scaling (keeps the global gene distribution).

    per_cell_scaling, cell_scal_clip_min, cell_scal_clip_max :
        After inverse √‑transform, force each cell’s total count to equal the
        original library size.

    beta_shrink, shrink_thresh :
        Conditional shrinkage of very small positive entries (helps Poisson loss).

    pca_weight : float ∈ [0, 1]
        Fraction of the PCA‑reconstructed HVG signal blended into the diffusion
        output. ``0`` disables the PCA augmentation.

    pca_n_components : int or ``None``
        Desired number of PCA components for the low‑rank reconstruction.
        If ``None`` (default) the number is chosen automatically so that at
        least 90 % of the variance in the HVG sub‑matrix is retained
        (capped by ``hvgs``).

    extreme_clip_percentile : float ∈ (0,100)
        Upper percentile used for per‑gene extreme‑value clipping before the
        inverse √‑transform.

    final_knn_smoothing : bool
        Perform a light extra smoothing of the final matrix with weight
        ``final_smooth_weight`` (default ``False``).

    final_smooth_weight : float ∈ [0, 1]
        Weight of the extra k‑NN smoothing step (only used if
        ``final_knn_smoothing=True``).

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float non‑negative denoised count matrix (same shape as input).
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks and deterministic RNG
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

    if decay is None:
        decay = 0.25

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(5000, int(0.30 * n_genes))

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows sum to 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (graph construction only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "HVGs for graph building")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Determine the number of PCA dimensions (if not supplied)
    # ------------------------------------------------------------------
    if n_pca is None:
        # Use enough PCs to explain 90 % of variance of the HVG sub‑matrix
        max_try = min(150, hvgs.size)
        # Compute a modest SVD to estimate cumulative variance
        U, S, VT = randomized_svd(
            X_graph,
            n_components=max_try,
            random_state=rnd,
            n_iter=5,
            power_iteration_normalizer="auto",
        )
        var_explained = np.cumsum(S ** 2) / np.sum(S ** 2)
        n_pca_est = np.searchsorted(var_explained, 0.90) + 1
        n_pca = int(np.clip(n_pca_est, 10, max_try))
        if verbose:
            print("[magic_denoise] chose n_pca =", n_pca, "to capture ≥90 % variance")

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Choose diffusion time `t` (if not supplied)
    # ------------------------------------------------------------------
    if t is None:
        t = _estimate_optimal_t(diff_op, max_t=8, min_t=2, epsilon=0.05)
        if verbose:
            print("[magic_denoise] auto‑estimated diffusion time t =", t)
    else:
        t = max(0, int(t))

    # ------------------------------------------------------------------
    # 7️⃣  Diffusion of the *full* normalised matrix
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_norm.copy()

    # ------------------------------------------------------------------
    # 8️⃣  Blend diffusion with raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        blended = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm
    else:
        blended = diffused

    # ------------------------------------------------------------------
    # 9️⃣  Optional low‑rank PCA augmentation on HVGs
    # ------------------------------------------------------------------
    if pca_weight > 0.0 and hvgs.size > 0:
        # Determine number of components if the user left it as ``None``
        if pca_n_components is None:
            # Keep at most 90% variance, but never exceed hvgs‑1
            max_pc = min(hvgs.size - 1, 150)
            # Use the singular values from the previous SVD (if available)
            # otherwise compute a fresh SVD on the HVG sub‑matrix
            Utmp, Stmp, Vtmp = randomized_svd(
                X_graph,
                n_components=max_pc,
                random_state=rnd,
                n_iter=5,
                power_iteration_normalizer="auto",
            )
            var_explained = np.cumsum(Stmp ** 2) / np.sum(Stmp ** 2)
            n_pc = np.searchsorted(var_explained, 0.90) + 1
            pca_n_components = int(np.clip(n_pc, 1, max_pc))
        else:
            pca_n_components = int(pca_n_components)

        if pca_n_components > 0:
            if verbose:
                print("[magic_denoise] PCA reconstruction on HVGs "
                      f"with {pca_n_components} components (weight {pca_weight})")
            pca_rec = _pca_reconstruct_hvg(X_norm, hvgs, pca_n_components, random_state=rnd)
            blended[:, hvgs] = (
                (1.0 - pca_weight) * blended[:, hvgs] + pca_weight * pca_rec
            )
        else:
            if verbose:
                print("[magic_denoise] PCA augmentation skipped (n_comp=0)")

    # ------------------------------------------------------------------
    # 1️⃣0️⃣  Extreme‑value clipping BEFORE inverse √‑transform
    # ------------------------------------------------------------------
    if extreme_clip_percentile is not None:
        blended = _clip_extremes(blended, percentile=extreme_clip_percentile)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse √‑transform → (approx.) counts and restore per‑cell size
    # ------------------------------------------------------------------
    data = np.square(blended)                     # (√‑space)² → count‑like
    data = data * libsize_sqrt[:, None]           # re‑apply per‑cell library size

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Gene‑wise proportion scaling
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] gene‑wise proportion scaling (clip "
                  f"{gene_scale_clip_min}-{gene_scale_clip_max})")
        data = _scale_by_gene_proportions(
            denoised=data,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Per‑cell library re‑scaling
    # ------------------------------------------------------------------
    if per_cell_scaling:
        if verbose:
            print("[magic_denoise] per‑cell library re‑scaling (clip "
                  f"{cell_scal_clip_min}-{cell_scal_clip_max})")
        target_row_sums = X_arr.sum(axis=1).astype(np.float64)
        data = _scale_rows_to_target(
            matrix=data,
            target_row_sums=target_row_sums,
            clip_min=cell_scal_clip_min,
            clip_max=cell_scal_clip_max,
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of tiny values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β="
                  f"{beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Optional very light k‑NN smoothing of the final matrix
    # ------------------------------------------------------------------
    if final_knn_smoothing and final_smooth_weight > 0.0:
        if verbose:
            print("[magic_denoise] final k‑NN smoothing (weight "
                  f"{final_smooth_weight})")
        # Re‑use the same diffusion operator – a single step is enough.
        smoothed = diff_op.dot(data)
        data = (1.0 - final_smooth_weight) * data + final_smooth_weight * smoothed

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # ✅  Return dense denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return data
