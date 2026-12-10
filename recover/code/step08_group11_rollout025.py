# ----------------------------------------------------------------------
#  MAGIC‑V2 – enhanced diffusion denoiser (reverse‑normalisation)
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


def _select_hvg(X, n_hvg):
    """
    Select the most variable genes (by variance) from matrix X.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Data matrix (any non‑negative transformation, e.g. sqrt‑counts).
    n_hvg : int or None
        Number of HVGs to keep. ``None`` or non‑positive returns all genes.

    Returns
    -------
    hvgs : np.ndarray of int
        Column indices of selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X.shape[1]:
        return np.arange(X.shape[1])

    # variance across cells (float64 needed for stability)
    variances = np.var(X, axis=0)
    # argpartition for speed – unordered top‑k
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step: matrix‑vector multiplication."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute (I + P + … + Pⁿ) / (n+1) @ data.
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress entries 0 < x < `thresh` by   x → x²/(x+β).

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional
        Upper bound for values considered “small”.

    Returns
    -------
    np.ndarray, same shape as ``X``.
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
                               clip_min=0.2, clip_max=5.0):
    """
    Rescale each gene so that its total count matches the original marginal.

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
                          clip_min=0.5, clip_max=2.0, eps=1e-12):
    """
    Scale each cell (row) so that its library size equals the target.

    Parameters
    ----------
    matrix : np.ndarray, shape (n_cells, n_genes)
        Matrix to be rescaled (modified in‑place).
    target_row_sums : np.ndarray, shape (n_cells,)
        Desired row sums (e.g. original library sizes).
    clip_min, clip_max : float, optional
        Minimum / maximum allowed scaling factor per cell.
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    matrix : np.ndarray (same object, scaled in‑place)
    """
    cur = matrix.sum(axis=1)
    scale = np.divide(target_row_sums, cur + eps,
                      out=np.ones_like(target_row_sums), where=cur > eps)
    np.clip(scale, clip_min, clip_max, out=scale)
    matrix *= scale[:, None]
    return matrix


def _pca_reconstruct_hvg(X, hvgs, n_components, random_state):
    """
    Low‑rank reconstruction of the HVG sub‑matrix using randomized SVD.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Data matrix on which PCA is performed (here the sqrt‑transformed data).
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
        return np.empty((X.shape[0], 0), dtype=np.float64)

    X_hvg = X[:, hvgs]

    U, S, VT = randomized_svd(
        X_hvg,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer='auto',
    )
    X_rec = (U * S) @ VT
    np.maximum(X_rec, 0, out=X_rec)   # enforce non‑negativity
    return X_rec


def _pca_reconstruct_full(X, n_components, random_state):
    """
    Low‑rank reconstruction of the full matrix using randomized SVD.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Data matrix (sqrt‑transformed).
    n_components : int
        Number of singular vectors to retain.
    random_state : np.random.RandomState

    Returns
    -------
    X_rec : np.ndarray, shape (n_cells, n_genes)
        Non‑negative low‑rank reconstruction of X.
    """
    if n_components <= 0:
        return np.empty_like(X)

    U, S, VT = randomized_svd(
        X,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer='auto',
    )
    X_rec = (U * S) @ VT
    np.maximum(X_rec, 0, out=X_rec)
    return X_rec


# ----------------------------------------------------------------------
#  Main denoising routine (magic_denoise)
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
    shrink_thresh=1.0,
    blend_alpha=0.85,
    cumulative=True,
    pca_hvg_weight=0.35,
    pca_hvg_n_components=50,
    pca_full_weight=0.25,
    pca_full_n_components=30,
    per_cell_scaling=True,
    cell_scal_clip_min=0.5,
    cell_scal_clip_max=2.0,
    gene_scaling=False,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.25,
    gene_scale_clip_max=5.0,
    verbose=False,
    **kwargs,
):
    """
    MAGIC‑V2 – diffusion denoiser that respects the reverse‑normalisation
    principle (diffuse in √‑space, then apply an exact inverse transform).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Passed to :class:`graphtools.Graph`. Reasonable defaults are chosen.

    n_hvg : int or None
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(6000, 0.35·n_genes)``.

    beta_shrink, shrink_thresh :
        Parameters for conditional small‑value shrinkage (helps Poisson loss).

    blend_alpha : float in [0, 1]
        Weight of the diffused matrix when blended with the raw √‑space data.

    cumulative : bool, default True
        Use cumulative‑average diffusion (`True`) or a single‑step diffusion
        (`False`).

    pca_hvg_weight, pca_hvg_n_components :
        Low‑rank HVG‑only PCA augmentation weight and components.

    pca_full_weight, pca_full_n_components :
        Low‑rank full‑matrix PCA augmentation weight and components.

    per_cell_scaling : bool, default True
        After the inverse √‑transform, force each cell’s total count to equal
        the original library size (with optional clipping).

    cell_scal_clip_min, cell_scal_clip_max :
        Minimum / maximum allowed per‑cell scaling factor.

    gene_scaling : bool, default False
        If True, rescale each gene to match its original marginal (optional).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters for gene‑wise proportion scaling (used only if
        ``gene_scaling=True``).

    verbose : bool, default ``False``
        Print progress information when set.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float non‑negative denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks and defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense ndarray (float64) – required for diffusion & PCA.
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
        decay = 0.30

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(6000, int(0.35 * n_genes))

    if n_pca is None:
        n_pca = min(150, n_hvg)

    # sanity checks for the blending / augmentation weights
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be in [0, 1]")
    if not (0.0 <= pca_hvg_weight <= 1.0):
        raise ValueError("pca_hvg_weight must be in [0, 1]")
    if not (0.0 <= pca_full_weight <= 1.0):
        raise ValueError("pca_full_weight must be in [0, 1]")

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, decay={decay}, n_hvg={n_hvg}")

    # --------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe)
    # --------------------------------------------------------------
    # y = sqrt(x + 0.5)  – unbiased for Poisson counts
    X_sqrt = np.sqrt(X_arr + 0.5)

    # --------------------------------------------------------------
    # 2️⃣  HVG selection (graph construction only)
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_sqrt, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "HVGs for the graph")

    X_graph = X_sqrt[:, hvgs]

    # --------------------------------------------------------------
    # 3️⃣  Build cell‑cell graph (graphtools)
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
    # 4️⃣  Diffuse the *full* √‑space matrix
    # --------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _cumulative_diffuse(X_sqrt, diff_op, t)
        else:
            diffused = X_sqrt.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_sqrt.copy()

    # --------------------------------------------------------------
    # 5️⃣  Blend diffusion with the raw √‑space matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        blended = blend_alpha * diffused + (1.0 - blend_alpha) * X_sqrt
    else:
        blended = diffused

    # --------------------------------------------------------------
    # 6️⃣  Optional HVG‑only PCA augmentation
    # --------------------------------------------------------------
    if pca_hvg_weight > 0.0 and hvgs.size > 0:
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp = min(pca_hvg_n_components, max_possible)
        if n_comp > 0:
            if verbose:
                print("[magic_denoise] HVG‑PCA: n_comp =", n_comp,
                      "weight =", pca_hvg_weight)
            pca_hvg_rec = _pca_reconstruct_hvg(
                X_sqrt, hvgs, n_comp, random_state=rnd
            )
            blended[:, hvgs] = (
                (1.0 - pca_hvg_weight) * blended[:, hvgs]
                + pca_hvg_weight * pca_hvg_rec
            )

    # --------------------------------------------------------------
    # 7️⃣  Optional full‑matrix PCA augmentation
    # --------------------------------------------------------------
    if pca_full_weight > 0.0:
        max_possible_full = min(blended.shape[0] - 1, blended.shape[1] - 1)
        n_comp_full = min(pca_full_n_components, max_possible_full)
        if n_comp_full > 0:
            if verbose:
                print("[magic_denoise] full‑matrix PCA: n_comp =", n_comp_full,
                      "weight =", pca_full_weight)
            pca_full_rec = _pca_reconstruct_full(
                X_sqrt, n_comp_full, random_state=rnd
            )
            blended = (1.0 - pca_full_weight) * blended + pca_full_weight * pca_full_rec

    # --------------------------------------------------------------
    # 8️⃣  Exact inverse Ansatz: (√)² – 0.5  → approximate raw counts
    # --------------------------------------------------------------
    denoised = np.square(blended) - 0.5
    # Numerical safety – clip to zero (cannot have negative counts)
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 9️⃣  Optional gene‑wise proportion scaling
    # --------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise proportion scaling")
        denoised = _scale_by_gene_proportions(
            denoised,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # --------------------------------------------------------------
    # 🔟  Per‑cell library re‑scaling (rows → original sums)
    # --------------------------------------------------------------
    if per_cell_scaling:
        if verbose:
            print("[magic_denoise] applying per‑cell library re‑scaling")
        target_row_sums = X_arr.sum(axis=1).astype(np.float64)
        denoised = _scale_rows_to_target(
            matrix=denoised,
            target_row_sums=target_row_sums,
            clip_min=cell_scal_clip_min,
            clip_max=cell_scal_clip_max,
        )

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Conditional shrinkage of tiny positive values
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Final safety – enforce non‑negativity (again)
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    return denoised
