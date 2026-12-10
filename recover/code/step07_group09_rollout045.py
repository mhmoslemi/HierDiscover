# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style diffusion denoiser (self‑contained)
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd


# ----------------------------------------------------------------------
#  Helper functions (top‑level, no closures)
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
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _cumulative_multi_scale(data, diff_op, t_small, t_big):
    """
    Compute two cumulative‑average diffusion results:

      avg_small = (I + P + … + P^{t_small}) / (t_small+1)
      avg_big   = (I + P + … + P^{t_big})   / (t_big+1)

    The same diffusion walk is performed only once.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix on which diffusion is applied.
    diff_op : scipy.sparse matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    t_small, t_big : int
        Number of diffusion steps for the short‑ and long‑range averages.
        ``t_big`` must be >= ``t_small``.

    Returns
    -------
    avg_small, avg_big : np.ndarray
        Two averaged diffusion matrices (same shape as *data*).
    """
    # initialise accumulators with the identity step (t = 0)
    accum_small = data.copy()
    accum_big = data.copy()
    cur = data

    for i in range(1, t_big + 1):
        cur = diff_op.dot(cur)
        accum_big += cur
        if i <= t_small:
            accum_small += cur

    avg_big = accum_big / (t_big + 1)
    avg_small = accum_small / (t_small + 1)
    return avg_small, avg_big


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
    # Reconstruction: (U * S) @ VT
    X_rec = (U * S) @ VT
    np.maximum(X_rec, 0, out=X_rec)  # enforce non‑negativity
    return X_rec


def _scale_by_gene_proportions(denoised, original, lam=1.0,
                               clip_min=0.2, clip_max=5.0):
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


def _scale_rows_to_target(matrix, target_row_sums, clip_min=0.5,
                          clip_max=2.0, eps=1e-12):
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


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t_small=2,
    t_big=6,
    weight_small=0.6,
    alpha=0.1,
    n_pca=None,
    n_hvg=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend_alpha=0.7,
    pca_weight=0.4,
    pca_n_components=50,
    per_cell_scaling=True,
    cell_scal_clip_min=0.5,
    cell_scal_clip_max=2.0,
    beta_shrink=0.10,
    shrink_thresh=0.5,
    gene_scaling=False,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.25,
    gene_scale_clip_max=4.0,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style diffusion denoiser with multi‑scale diffusion
    and lazy random‑walk regularisation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t_small, t_big, weight_small, alpha, n_pca, n_hvg, decay,
    knn_max, random_state, n_jobs :
        Graph‑construction / diffusion parameters. Reasonable defaults are
        chosen if ``None`` is supplied.

    blend_alpha : float in [0, 1]
        Weight of the diffused matrix when blended with the raw normalised one.

    pca_weight : float in [0, 1]
        Fraction of the PCA‑reconstructed HVG signal mixed into the diffusion
        output. ``0`` disables the PCA augmentation.

    pca_n_components : int
        Number of singular vectors kept for the low‑rank reconstruction.

    per_cell_scaling : bool, default True
        After the inverse √‑transform, force each cell’s total count to equal
        the original library size (with optional clipping).

    cell_scal_clip_min, cell_scal_clip_max :
        Minimum / maximum allowed per‑cell scaling factors when
        ``per_cell_scaling`` is enabled.

    beta_shrink, shrink_thresh :
        Parameters for the conditional small‑value shrinkage.

    gene_scaling, gene_scal_lambda, gene_scale_clip_min,
    gene_scale_clip_max :
        If ``True``, rescale each gene to match its original marginal.

    verbose : bool, default ``False``
        Print progress information when set.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float non‑negative denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic sanity checks and defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- hyper‑parameter defaults --------------------
    if knn is None:
        knn = max(15, int(0.02 * n_cells))
    knn = min(knn, n_cells - 1)

    if t_small is None:
        t_small = 2
    if t_big is None:
        t_big = 6
    if t_big < t_small:
        t_small, t_big = t_big, t_small

    if decay is None:
        decay = 0.30

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(6000, int(0.35 * n_genes))

    if n_pca is None:
        n_pca = min(150, n_hvg)

    # sanity checks
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be between 0 and 1")
    if not (0.0 <= pca_weight <= 1.0):
        raise ValueError("pca_weight must be between 0 and 1")
    if not (0.0 <= weight_small <= 1.0):
        raise ValueError("weight_small must be between 0 and 1")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be between 0 and 1")
    if pca_n_components < 0:
        raise ValueError("pca_n_components must be non‑negative")

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t_small={t_small}, t_big={t_big}, weight_small={weight_small}, alpha={alpha}")
        print("[magic_denoise] blend_alpha=", blend_alpha,
              "pca_weight=", pca_weight, "pca_n_components=", pca_n_components)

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
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph")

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
    diff_op = graph.diff_op  # row‑stochastic transition matrix (CSR)

    # --------------------------------------------------------------
    # 5️⃣  Lazy random‑walk (self‑loop) – keeps a fraction of the original
    # --------------------------------------------------------------
    if alpha > 0.0:
        I = sp.eye(diff_op.shape[0], format='csr')
        diff_op = (1.0 - alpha) * diff_op + alpha * I

    # --------------------------------------------------------------
    # 6️⃣  Multi‑scale cumulative diffusion
    # --------------------------------------------------------------
    avg_small, avg_big = _cumulative_multi_scale(
        X_norm, diff_op, t_small=t_small, t_big=t_big
    )

    # Weighted blend of the two scales
    diffused = weight_small * avg_small + (1.0 - weight_small) * avg_big

    # --------------------------------------------------------------
    # 7️⃣  Blend diffusion with the raw normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        blended = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm
    else:
        blended = diffused

    # --------------------------------------------------------------
    # 8️⃣  PCA‑based low‑rank augmentation on HVGs (optional)
    # --------------------------------------------------------------
    if pca_weight > 0.0 and hvgs.size > 0:
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp = min(pca_n_components, max_possible)
        if n_comp > 0:
            if verbose:
                print("[magic_denoise] PCA reconstruction on",
                      hvgs.size, "HVGs with", n_comp, "components")
            pca_rec = _pca_reconstruct_hvg(
                X_norm, hvgs, n_comp, random_state=rnd
            )
            blended[:, hvgs] = (
                (1.0 - pca_weight) * blended[:, hvgs] + pca_weight * pca_rec
            )
        elif verbose:
            print("[magic_denoise] skipped PCA (n_comp=0)")

    # --------------------------------------------------------------
    # 9️⃣  Inverse √‑transform → (approx.) counts and restore per‑cell library size
    # --------------------------------------------------------------
    data = np.square(blended)                     # (√‑space)² → count‑like
    data = data * libsize_sqrt[:, None]           # re‑apply per‑cell library size

    # --------------------------------------------------------------
    # 🔟  Gene‑wise proportion scaling (optional – off by default)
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
