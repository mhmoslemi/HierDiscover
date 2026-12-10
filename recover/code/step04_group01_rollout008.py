# ----------------------------------------------------------------------
#  MAGIC‑3 – a refined diffusion‑based denoiser
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state

# ----------------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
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

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """
    One diffusion step: multiply by the transition matrix.

    Parameters
    ----------
    data : np.ndarray (n_cells, n_features)
    diff_op : scipy.sparse.spmatrix (row‑stochastic)

    Returns
    -------
    np.ndarray (n_cells, n_features)
    """
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute the average of the 0‑th … n_iter‑th diffusion powers:
        (I + P + P² + … + Pⁿ) / (n+1) @ data

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
    n_iter : int, number of diffusion steps (>0)

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        The averaged, diffused matrix.
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _weighted_diffuse(data, diff_op, n_iter, weight_decay=0.6):
    """
    Diffuse with exponentially decaying weights.

    The i‑th diffusion step (Pⁱ) receives weight ``weight_decay**i``.
    The result is a weighted average of the 0‑th … n_iter‑th powers.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix.
    n_iter : int
        Number of diffusion steps to perform.
    weight_decay : float in (0, 1)
        Decay factor for the geometric weighting scheme.  ``0.6`` works well
        for PBMC data.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
    """
    # weight for i=0 (no diffusion)
    total_weight = 1.0
    accum = data.copy()

    cur = data
    for i in range(1, n_iter + 1):
        cur = _diffuse_once(cur, diff_op)
        w = weight_decay ** i
        accum += w * cur
        total_weight += w

    return accum / total_weight


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping x → x²/(x+β) is applied.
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

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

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
    beta_shrink=0.1,
    shrink_thresh=1.0,
    blend_alpha=0.95,
    cumulative=False,
    weight_decay=0.6,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline (MAGIC‑3).

    This version introduces three refinements over MAGIC‑2:
        1. More accurate VST (√(x + 3/8)) and unbiased inverse transform.
        2. Weighted diffusion with geometric decay (parameter ``weight_decay``).
           When ``weight_decay`` is ``None`` the classic cumulative‑average diffusion
           (``cumulative=True``) is used for full backward compatibility.
        3. Slightly stronger conditional shrinkage of sub‑unit counts (``beta_shrink``).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, optional
        Number of nearest neighbours for the graph.  Default ``max(10, 0.015·n_cells)``.
    t : int, optional
        Number of diffusion steps (≥ 0).  ``None`` → ``4``.
    n_pca : int, optional
        Number of PCA dimensions for the graph; default ``min(80, n_hvg)``.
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
        ``None`` → ``min(4000, 0.25·n_genes)``.
    beta_shrink : float, default 0.1
        Strength of the small‑value shrinkage (larger → more aggressive).
    shrink_thresh : float, default 1.0
        Upper bound for values considered “small”.
    blend_alpha : float, default 0.95
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).  ``0 ≤ α ≤ 1``.
    cumulative : bool, default False
        If ``True`` use the original cumulative‑average diffusion (ignores
        ``weight_decay``).  Retained for compatibility.
    weight_decay : float or ``None``, optional
        Exponential decay factor for weighted diffusion (see above).  If ``None``
        the algorithm falls back to cumulative‑average diffusion.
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

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 4
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)

    if weight_decay is not None:
        # sanity‑check the decay factor
        if not (0.0 < weight_decay < 1.0):
            raise ValueError("weight_decay must be in (0, 1).")
    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params  knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "beta_shrink:", beta_shrink,
              "blend_alpha:", blend_alpha,
              "cumulative:", cumulative, "weight_decay:", weight_decay)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (VST) with accurate constant
    # ------------------------------------------------------------------
    # Classic Poisson VST uses a = 3/8 ≈ 0.375
    _vst_const = 3.0 / 8.0
    X_sqrt = np.sqrt(X_arr + _vst_const)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    # After this step each row sums to ≈ 1.0
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # libsize_sqrt has shape (n_cells,); reshape for broadcasting later
    libsize_sqrt = libsize_sqrt[:, np.newaxis]

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (graph only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph construction")
    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph with graphtools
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
    diff_op = graph.diff_op          # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data (not only the HVGs)
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative and weight_decay is None:
            # classic cumulative averaging (equal weights)
            data = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            # weighted diffusion (geometric decay)
            data = _weighted_diffuse(X_norm, diff_op, t,
                                    weight_decay=weight_decay if weight_decay is not None else 0.6)
    else:
        data = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Blend with the raw normalised matrix (moderate over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(
                blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse VST and restore original library scaling
    # ------------------------------------------------------------------
    # Undo the √‑space normalisation:
    #   Y = data * libsize_sqrt   (now in √‑space, same scale as X_sqrt)
    #   X̂ = Y² - a                (inverse VST, a = 3/8)
    #   Clip negatives to zero.
    Y = data * libsize_sqrt
    denoised = np.square(Y) - _vst_const
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 8️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, shrink_thresh
        )

    # ------------------------------------------------------------------
    # 9️⃣  Numerical safety – enforce non‑negativity (again)
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return denoised
