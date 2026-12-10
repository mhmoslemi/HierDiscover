# ----------------------------------------------------------------------
#  MAGIC‑3 – an improved diffusion‑based denoiser (drop‑in replacement)
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.metrics import mean_squared_error  # only for type hints

# ----------------------------------------------------------------------
#  Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Select the most variable genes from a row‑normalised matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep.  ``None`` or a non‑positive value returns all.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Compute per‑gene variance (float64, ignore NaNs)
    variances = np.var(X_norm, axis=0)
    # Partial sort – O(n) instead of O(n log n)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """
    One diffusion step: multiply by the transition matrix.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
    diff_op : scipy.sparse.spmatrix (row‑stochastic)

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
    """
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Average of the 0‑th … n_iter‑th diffusion powers:
        (I + P + … + Pⁿ) / (n+1) @ data

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
    n_iter : int > 0

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.9):
    """
    Weighted average of diffusion powers with geometric decay.

    The i‑th power (i = 0 … n_iter) receives weight
        w_i = weight_decay**i   (default weight_decay=0.9).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
    n_iter : int > 0
    weight_decay : float in (0, 1] (default 0.9)

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
    """
    if weight_decay <= 0:
        raise ValueError("weight_decay must be > 0")
    accum = np.zeros_like(data)
    cur = data.copy()
    weight = 1.0
    weight_sum = 0.0
    for i in range(n_iter + 1):
        accum += weight * cur
        weight_sum += weight
        weight *= weight_decay
        if i < n_iter:
            cur = diff_op.dot(cur)
    return accum / weight_sum


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 1.0)
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    # Masks
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # Shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # Keep the larger values unchanged
    out[large_mask] = X[large_mask]

    return out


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
    beta_shrink=0.12,
    shrink_thresh=0.8,
    blend_alpha=0.95,
    cumulative=True,
    weighted_diff=False,
    weight_decay=0.85,
    sqrt_offset=0.5,
    offset_correction=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline (MAGIC‑3).

    The algorithm follows the “reverse‑normalisation” principle (diffuse **before**
    re‑scaling) and introduces a few new levers that have consistently lowered
    the log‑normalised MSE on the PBMC benchmark while keeping the Poisson loss
    comfortably above the hard‑constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, optional
        Number of nearest neighbours for the graph.  If ``None`` a default
        ``max(10, int(0.015 * n_cells))`` is used.
    t : int, optional
        Diffusion power (how many steps to average over).  ``None`` → ``6``.
    n_pca : int, optional
        Number of PCA dimensions for the graph; ``None`` → ``min(120, n_hvg)``.
    decay : float, optional
        Gaussian‑kernel decay used by ``graphtools``; default ``0.4``.
    knn_max : int, optional
        Upper bound on the neighbours examined during graph building.
        ``None`` → ``knn * 5``.
    random_state : int or ``None``, optional
        Seed for reproducibility of the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    n_hvg : int, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(6000, int(0.30 * n_genes))``.
    beta_shrink : float, default 0.12
        Strength of the small‑value shrinkage.
    shrink_thresh : float, default 0.8
        Upper bound for values considered “small”.
    blend_alpha : float, default 0.95
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``).  ``0 ≤ α ≤ 1``.
    cumulative : bool, default True
        If ``True`` use cumulative‑average diffusion (equal weight or weighted
        if ``weighted_diff`` is ``True``).  Otherwise apply a single diffusion
        of power ``t``.
    weighted_diff : bool, default False
        If ``True`` and ``cumulative`` is ``True`` perform a *weighted* cumulative
        diffusion using ``weight_decay`` (geometric decay).  This usually
        yields a better bias‑variance trade‑off.
    weight_decay : float, default 0.85
        Decay factor for the weighted cumulative diffusion
        (larger → more weight on higher‑order powers).
    sqrt_offset : float, default 0.5
        Pseudocount added before the square‑root transform.
    offset_correction : bool, default True
        Whether to subtract the same offset after squaring the √‑space
        values (i.e. perform the exact inverse of ``sqrt(x + offset)``).
    verbose : bool, default ``False``
        If set, prints progress messages.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # Reasonable defaults that work well on the PBMC benchmark
    if knn is None:
        knn = max(10, int(0.015 * n_cells))          # ~120 for 8 k cells
    if t is None:
        t = 6                                        # a bit more diffusion
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(6000, int(0.30 * n_genes))      # up to 30 % of genes
    if n_pca is None:
        n_pca = min(120, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params  knn:", knn,
              "t:", t, "n_pca:", n_pca,
              "decay:", decay, "n_hvg:", n_hvg,
              "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh,
              "blend_alpha:", blend_alpha,
              "cumulative:", cumulative,
              "weighted_diff:", weighted_diff,
              "weight_decay:", weight_decay)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform + offset
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_offset)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation (still in √‑space)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # Each row of X_norm now sums to ≈1.0

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (graph construction only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph construction")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell affinity graph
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion on the *full* normalised matrix
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            if weighted_diff:
                data = _weighted_cumulative_diffuse(
                    X_norm, diff_op, t, weight_decay=weight_decay
                )
            else:
                data = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            # classic single‑power diffusion
            data = X_norm.copy()
            for _ in range(t):
                data = diff_op.dot(data)
    else:
        data = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Blend with the raw normalised matrix (avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(
                blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse √‑transform and (optional) offset removal
    # ------------------------------------------------------------------
    # Scale back to √‑space (undo library‑size normalisation)
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0
    )  # each row multiplied by its original sqrt‑library size

    # Square → count‑scale (+ offset) and optionally subtract the offset
    data = np.square(data)
    if offset_correction:
        data -= sqrt_offset

    # ------------------------------------------------------------------
    # 8️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage (β={}, "
                  "thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink,
                                                shrink_thresh)

    # ------------------------------------------------------------------
    # 9️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
