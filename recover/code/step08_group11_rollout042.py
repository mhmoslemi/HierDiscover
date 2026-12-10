# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (self‑contained, no external I/O)
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd


# ----------------------------------------------------------------------
#  Helper functions (top level)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Return column indices of the most variable genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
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
    # use argpartition for speed – we need the top n_hvg variances
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step – matrix–vector multiplication."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Uniform average of the first (n_iter+1) diffusion powers:
        (I + P + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _weighted_cumulative_diffuse(data, diff_op, n_iter, decay_factor=0.5):
    """
    Exponentially weighted average of diffusion powers:

        Σ_{i=0}^n w_i P^i data   /   Σ_{i=0}^n w_i

    where w_i = decay_factor ** i  (0 < decay_factor < 1).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Normalised input matrix (rows sum to 1).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (P).
    n_iter : int
        Number of diffusion steps (t in the original API).
    decay_factor : float, default 0.5
        Multiplicative decay of the weights. 0.5 → w=[1,0.5,0.25,…].

    Returns
    -------
    weighted : np.ndarray, shape (n_cells, n_genes)
        Weighted diffusion result.
    """
    cur = data
    weight = 1.0                     # w_0
    accum = weight * cur
    total_weight = weight
    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        weight = decay_factor ** i
        accum += weight * cur
        total_weight += weight
    return accum / total_weight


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

    # keep larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]
    return out


def _scale_by_gene_proportions(denoised, original, lam=1.0,
                               clip_min=0.5, clip_max=2.0):
    """
    Rescale each gene so that its total count matches the original marginal.

    The regulariser ``lam`` prevents division‑by‑zero; the clipping limits
    avoid extreme amplification of very low‑expressed genes.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (still on the raw count scale).
    original : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix.
    lam : float, optional
        Pseudo‑count added to numerator and denominator.
    clip_min, clip_max : float, optional
        Minimum / maximum allowed scaling factor per gene.

    Returns
    -------
    denoised : np.ndarray (modified in‑place)
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _scale_rows_to_target(matrix, target_row_sums,
                          clip_min=0.8, clip_max=1.2, eps=1e-12):
    """
    Scale each row so that its sum equals the corresponding target value.

    Parameters
    ----------
    matrix : np.ndarray, shape (n_cells, n_genes)
        Matrix to be rescaled (modified in‑place).
    target_row_sums : np.ndarray, shape (n_cells,)
        Desired row sums (e.g. original library sizes).
    clip_min, clip_max : float, optional
        Minimum / maximum allowed scaling factor per cell.
    eps : float
        Small constant to avoid division by zero.

    Returns
    -------
    matrix : np.ndarray (the same object, scaled in‑place)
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

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑space matrix.
    hvgs : np.ndarray of int
        Column indices of the selected HVGs.
    n_components : int
        Number of singular vectors to retain.
    random_state : np.random.RandomState

    Returns
    -------
    X_rec : np.ndarray, shape (n_cells, len(hvgs))
        Non‑negative low‑rank reconstruction of the HVG sub‑matrix.
    """
    if n_components <= 0 or hvgs.size == 0:
        return np.empty((X_norm.shape[0], 0), dtype=np.float64)

    X_hvg = X_norm[:, hvgs]

    U, S, VT = randomized_svd(
        X_hvg,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer='auto',
    )
    X_rec = (U * S) @ VT
    np.maximum(X_rec, 0, out=X_rec)
    return X_rec


def _pca_reconstruct_full(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of the *full* normalised matrix using SVD.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑space matrix.
    n_components : int
        Number of singular vectors to retain.
    random_state : np.random.RandomState

    Returns
    -------
    X_rec : np.ndarray, shape (n_cells, n_genes)
        Non‑negative low‑rank reconstruction of the full matrix.
    """
    if n_components <= 0:
        return np.empty_like(X_norm)

    U, S, VT = randomized_svd(
        X_norm,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer='auto',
    )
    X_rec = (U * S) @ VT
    np.maximum(X_rec, 0, out=X_rec)
    return X_rec


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    diffusion_decay_factor=0.5,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    beta_shrink=0.20,
    shrink_thresh=1.0,
    blend_alpha=0.90,
    cumulative=False,               # retained for compatibility (ignored when decay_factor!=1)
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.5,
    gene_scale_clip_max=2.0,
    pca_hvg_weight=0.30,
    pca_hvg_n_components=50,
    pca_full_weight=0.10,
    pca_full_n_components=30,
    per_cell_scaling=True,
    cell_scal_clip_min=0.8,
    cell_scal_clip_max=1.2,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style diffusion denoiser.

    The pipeline follows the *reverse‑normalisation* principle
    (diffuse in √‑space, then revert) and adds several refinements that
    improve log‑MSE while keeping the Poisson loss under the required
    threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Passed to :class:`graphtools.Graph`. Reasonable defaults are chosen.

    diffusion_decay_factor : float in (0, 1)
        Exponential decay for the weighted cumulative diffusion.
        ``0.5`` → weights [1, 0.5, 0.25,…]. Smaller values give
        a sharper focus on early diffusion steps (less smoothing).

    n_hvg : int or None
        Number of highly‑variable genes for the graph.
        ``None`` → ``min(6000, 0.35·n_genes)``.

    beta_shrink, shrink_thresh :
        Parameters for the conditional small‑value shrinkage.

    blend_alpha : float in [0, 1]
        Weight of the diffused matrix when blended with the raw normalised one.

    cumulative : bool, default False
        Kept for backward compatibility. When ``True`` the classic
        uniform cumulative diffusion is used; otherwise the weighted
        version above is employed.

    gene_scaling, gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters for the gene‑wise proportion scaling step.

    pca_hvg_weight, pca_hvg_n_components :
        Fraction of the HVG‑only PCA signal mixed into the diffusion output
        and the number of components kept.

    pca_full_weight, pca_full_n_components :
        Same as above but for a full‑matrix PCA augmentation.

    per_cell_scaling, cell_scal_clip_min, cell_scal_clip_max :
        Row‑wise library‑size re‑scaling after the inverse √‑transform.

    verbose : bool, default ``False``
        Print progress information when set.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float non‑negative denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # densify early – all downstream steps require a dense view
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- hyper‑parameter defaults --------------------
    if knn is None:
        knn = max(15, int(0.02 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 5

    if decay is None:
        decay = 0.30  # sharper kernel → more local smoothing

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(6000, int(0.35 * n_genes))

    if n_pca is None:
        n_pca = min(150, n_hvg)

    # sanity checks for new arguments
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be between 0 and 1")
    if not (0.0 < diffusion_decay_factor <= 1.0):
        raise ValueError("diffusion_decay_factor must be in (0, 1]")
    if not (0.0 <= pca_hvg_weight <= 1.0):
        raise ValueError("pca_hvg_weight must be between 0 and 1")
    if not (0.0 <= pca_full_weight <= 1.0):
        raise ValueError("pca_full_weight must be between 0 and 1")
    if pca_hvg_n_components < 0 or pca_full_n_components < 0:
        raise ValueError("Number of PCA components must be non‑negative")

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, decay={decay}, n_hvg={n_hvg},")
        print("[magic_denoise] blend_alpha=", blend_alpha,
              "decay_factor=", diffusion_decay_factor)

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
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised matrix
    # --------------------------------------------------------------
    if t > 0:
        if cumulative:
            # Classic uniform cumulative diffusion (kept for compatibility)
            diffused = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            # Weighted cumulative diffusion (default)
            diffused = _weighted_cumulative_diffuse(
                X_norm, diff_op, t, decay_factor=diffusion_decay_factor
            )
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
    # 7️⃣  PCA‑based low‑rank augmentation on HVGs (optional)
    # --------------------------------------------------------------
    if pca_hvg_weight > 0.0 and hvgs.size > 0:
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp_hvg = min(pca_hvg_n_components, max_possible)
        if n_comp_hvg > 0:
            if verbose:
                print("[magic_denoise] HVG‑PCA reconstruction:",
                      n_comp_hvg, "components")
            pca_hvg_rec = _pca_reconstruct_hvg(
                X_norm, hvgs, n_comp_hvg, random_state=rnd
            )
            blended[:, hvgs] = (
                (1.0 - pca_hvg_weight) * blended[:, hvgs] +
                pca_hvg_weight * pca_hvg_rec
            )

    # --------------------------------------------------------------
    # 8️⃣  Full‑matrix low‑rank augmentation (optional)
    # --------------------------------------------------------------
    if pca_full_weight > 0.0:
        max_possible_full = min(blended.shape[0] - 1, blended.shape[1] - 1)
        n_comp_full = min(pca_full_n_components, max_possible_full)
        if n_comp_full > 0:
            if verbose:
                print("[magic_denoise] full‑matrix PCA reconstruction:",
                      n_comp_full, "components")
            pca_full_rec = _pca_reconstruct_full(
                X_norm, n_comp_full, random_state=rnd
            )
            blended = (
                (1.0 - pca_full_weight) * blended +
                pca_full_weight * pca_full_rec
            )

    # --------------------------------------------------------------
    # 9️⃣  Inverse √‑transform → (approx.) counts and restore per‑cell library size
    # --------------------------------------------------------------
    data = np.square(blended)               # back to count‑like space
    data = data * libsize_sqrt[:, None]     # re‑apply per‑cell library factor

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
        data = _shrink_small_values_conditional(
            data,
            beta_shrink,
            shrink_thresh,
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # --------------------------------------------------------------
    # ✅  Return denoised matrix (dense ndarray, same shape as input)
    # --------------------------------------------------------------
    return data
