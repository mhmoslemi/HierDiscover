# ----------------------------------------------------------------------
#  magic_v2 – enhanced MAGIC‑style diffusion denoiser
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd
from scipy.sparse.linalg import eigs

# ----------------------------------------------------------------------
#  Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """Return column indices of the most‑variable genes."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # argpartition gives the n_hvg biggest variances (unsorted)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step (matrix‑vector multiplication)."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter, eps=1e-5):
    """
    Compute the average of the first (n_iter+1) diffusion powers:
        (I + P + … + Pⁿ) / (n+1) @ data

    The loop stops early if the change is smaller than ``eps`` (max‑norm).
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        if np.max(np.abs(cur - accum / (_ + 1))) < eps:
            # convergence – early exit
            break
        accum += cur
    return accum / (n_iter + 1)


def _shrink_small_values_conditional(X, beta, thresh=0.8):
    """
    Compress entries 0 < x < ``thresh`` by   x → x²/(x+β) .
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


def _scale_by_gene_proportions(denoised, original,
                               lam=0.5,
                               clip_min=0.5, clip_max=2.0):
    """
    Rescale each gene so that its total count matches the original marginal.
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _scale_rows_to_target(matrix,
                          target_row_sums,
                          clip_min=0.7,
                          clip_max=1.5,
                          eps=1e-12):
    """
    Scale each row so that its sum equals the corresponding target value.
    """
    cur = matrix.sum(axis=1)
    scale = np.divide(target_row_sums, cur + eps,
                      out=np.ones_like(target_row_sums), where=cur > eps)
    np.clip(scale, clip_min, clip_max, out=scale)
    matrix *= scale[:, None]
    return matrix


def _pca_reconstruct_hvg(X_norm, hvgs, n_components, random_state):
    """
    Low‑rank reconstruction of the HVG sub‑matrix using randomized SVD.
    Returns the reconstructed matrix (non‑negative) and the fraction of
    Frobenius norm captured by the kept components.
    """
    if n_components <= 0 or hvgs.size == 0:
        return np.empty((X_norm.shape[0], 0), dtype=np.float64), 0.0

    X_hvg = X_norm[:, hvgs]

    # Full SVD on the sub‑matrix (truncated to n_components + a few spare)
    U, S, VT = randomized_svd(
        X_hvg,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer='auto',
    )
    # reconstruction (U*S) @ VT
    X_rec = (U * S) @ VT
    np.maximum(X_rec, 0, out=X_rec)

    # estimate variance explained by the retained components
    total_var = np.sum(X_hvg ** 2)
    rec_var = np.sum(X_rec ** 2)
    var_frac = rec_var / total_var if total_var > 0 else 0.0
    return X_rec, var_frac


def _pca_reconstruct_full(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of the full matrix using randomized SVD.
    Returns the reconstructed matrix (non‑negative) and the variance fraction.
    """
    if n_components <= 0:
        return np.empty_like(X_norm), 0.0

    U, S, VT = randomized_svd(
        X_norm,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer='auto',
    )
    X_rec = (U * S) @ VT
    np.maximum(X_rec, 0, out=X_rec)

    total_var = np.sum(X_norm ** 2)
    rec_var = np.sum(X_rec ** 2)
    var_frac = rec_var / total_var if total_var > 0 else 0.0
    return X_rec, var_frac


def _adaptive_diffusion_time(diff_op, eps=0.01, max_t=12):
    """
    Choose a diffusion time `t` such that λ₂⁽ᵗ⁾ ≈ eps,
    where λ₂ is the second‑largest eigenvalue of the transition matrix.
    The result is clipped to ``[1, max_t]``.
    """
    # Compute the two largest magnitude eigenvalues (the largest is 1)
    try:
        # ``eigs`` works on complex, non‑symmetric matrices.
        vals, _ = eigs(diff_op.T, k=2, which='LM')
        vals = np.real(vals)
    except Exception:  # fall back to a safe default if eigs fails
        return 5

    # sort descending (largest first)
    vals = np.sort(vals)[::-1]
    # λ₂ is the second eigenvalue (may be < 0)
    lambda2 = vals[1] if vals.shape[0] > 1 else 0.0
    # Guard against pathological values
    if lambda2 <= 0.0 or lambda2 >= 1.0:
        return 5

    # Solve λ₂⁽ᵗ⁾ = eps  →  t = log(eps)/log(λ₂)
    t_raw = np.log(eps) / np.log(lambda2)
    t = int(np.ceil(t_raw))
    t = max(1, min(max_t, t))
    return t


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
    beta_shrink=0.15,
    shrink_thresh=0.8,
    blend_alpha=0.95,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=0.5,
    gene_scale_clip_min=0.5,
    gene_scale_clip_max=2.0,
    pca_hvg_weight=0.5,
    pca_hvg_n_components=100,
    pca_full_weight=0.4,
    pca_full_n_components=80,
    per_cell_scaling=True,
    cell_scal_clip_min=0.7,
    cell_scal_clip_max=1.5,
    adaptive_t=True,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style diffusion denoiser (``magic_v2``).

    The pipeline follows the *reverse‑normalisation* principle
    (diffuse in √‑space, then revert) and adds a few data‑driven refinements:
        • adaptive diffusion time,
        • stronger low‑rank PCA augmentations,
        • tighter per‑cell and gene‑wise scaling,
        • more aggressive shrinkage of near‑zero values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(6000, 0.35·n_genes)``.

    beta_shrink, shrink_thresh :
        Controls the conditional shrinkage of tiny positive entries.

    blend_alpha : float in [0, 1]
        Weight of the diffused matrix when blended with the raw normalised one.

    cumulative : bool, default True
        Use cumulative‑average diffusion (``True``) or a single‑step diffusion.

    gene_scaling, gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters for gene‑wise proportion scaling.

    pca_hvg_weight, pca_hvg_n_components :
        Weight and number of components for the HVG‑only low‑rank augmentation.

    pca_full_weight, pca_full_n_components :
        Weight and number of components for the full‑matrix low‑rank augmentation.

    per_cell_scaling, cell_scal_clip_min, cell_scal_clip_max :
        Post‑processing step that restores each cell’s original library size
        (with optional clipping).

    adaptive_t : bool, default True
        If ``True`` and ``t`` is ``None`` choose an adaptive diffusion time
        from the second eigenvalue of the transition matrix.

    verbose : bool, default ``False``
        Print progress information when set.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float non‑negative denoised count‑like matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic sanity checks and defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # densify early – everything downstream works on a dense view
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ---- hyper‑parameter defaults ---------------------------------
    if knn is None:
        knn = max(15, int(0.02 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None and adaptive_t:
        # we will compute it later – placeholder for now
        t = None
    elif t is None:
        t = 5

    if decay is None:
        decay = 0.30  # sharper kernel → more local smoothing

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(6000, int(0.35 * n_genes))

    if n_pca is None:
        n_pca = min(150, n_hvg)

    # sanity checks for the new parameters
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be between 0 and 1")
    if not (0.0 <= pca_hvg_weight <= 1.0):
        raise ValueError("pca_hvg_weight must be between 0 and 1")
    if not (0.0 <= pca_full_weight <= 1.0):
        raise ValueError("pca_full_weight must be between 0 and 1")
    if pca_hvg_n_components < 0 or pca_full_n_components < 0:
        raise ValueError("Number of PCA components must be non‑negative")

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, decay={decay}, n_hvg={n_hvg}")

    # --------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows sum to 1)
    # --------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # shape (cells, genes)

    # --------------------------------------------------------------
    # 3️⃣  HVG selection (graph construction only)
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph construction")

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
    diff_op = graph.diff_op   # row‑stochastic transition matrix (sparse)

    # --------------------------------------------------------------
    # 5️⃣  Determine diffusion time if adaptive
    # --------------------------------------------------------------
    if t is None:
        # adaptive choice based on λ₂
        t = _adaptive_diffusion_time(diff_op, eps=0.01, max_t=12)
        if verbose:
            print("[magic_denoise] adaptive diffusion time selected:", t)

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
    # 8️⃣  PCA‑based low‑rank augmentation on HVGs (optional)
    # --------------------------------------------------------------
    if pca_hvg_weight > 0.0 and hvgs.size > 0:
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp_hvg = min(pca_hvg_n_components, max_possible)
        if n_comp_hvg > 0:
            if verbose:
                print("[magic_denoise] HVG‑PCA reconstruction:",
                      n_comp_hvg, "components")
            hvg_rec, var_frac_hvg = _pca_reconstruct_hvg(
                X_norm, hvgs, n_comp_hvg, random_state=rnd)
            # Optionally adapt the weight to the variance fraction
            w = pca_hvg_weight * var_frac_hvg
            w = np.clip(w, 0.0, pca_hvg_weight)   # never exceed user‑specified max
            blended[:, hvgs] = (1.0 - w) * blended[:, hvgs] + w * hvg_rec

    # --------------------------------------------------------------
    # 9️⃣  Optional full‑matrix low‑rank augmentation (optional)
    # --------------------------------------------------------------
    if pca_full_weight > 0.0:
        max_possible_full = min(blended.shape[0] - 1, blended.shape[1] - 1)
        n_comp_full = min(pca_full_n_components, max_possible_full)
        if n_comp_full > 0:
            if verbose:
                print("[magic_denoise] full‑matrix PCA reconstruction:",
                      n_comp_full, "components")
            full_rec, var_frac_full = _pca_reconstruct_full(
                X_norm, n_comp_full, random_state=rnd)
            w_full = pca_full_weight * var_frac_full
            w_full = np.clip(w_full, 0.0, pca_full_weight)
            blended = (1.0 - w_full) * blended + w_full * full_rec

    # --------------------------------------------------------------
    # 🔟  Inverse √‑transform → (approx.) counts and restore per‑cell library size
    # --------------------------------------------------------------
    data = np.square(blended)                     # back to count‑like space
    data = data * libsize_sqrt[:, None]           # re‑apply per‑cell library factor

    # --------------------------------------------------------------
    # 🔢  Gene‑wise proportion scaling (keeps global gene distribution)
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
        data = _shrink_small_values_conditional(
            data, beta_shrink, shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # --------------------------------------------------------------
    # ✅  Return denoised matrix (dense ndarray, same shape as input)
    # --------------------------------------------------------------
    return data
