# ----------------------------------------------------------------------
#  MAGIC‑3 – a tighter diffusion‑based denoiser
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.metrics import mean_squared_error  # needed only for type checking

# ----------------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """Select the n_hvg most variable genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep. ``None`` or non‑positive returns all genes.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Gene‑wise variance (float64, ignore NaNs)
    variances = np.var(X_norm, axis=0)
    # Partial sort – O(n) instead of O(n log n)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step: multiply by the transition matrix."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """Average of the 0‑th … n_iter‑th diffusion powers:

    (I + P + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """Compress very small positive entries while leaving larger ones untouched.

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

    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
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
    beta_shrink=0.07,
    shrink_thresh=1.0,
    blend_alpha=0.9,
    cumulative=True,
    offset=0.5,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline
    (MAGIC‑3).

    The algorithm follows the “reverse‑normalisation” principle (diffuse **before**
    the final library‑size rescaling) and adds three key fixes:
        1. Proper inverse of the √‑variance‑stabilising transform
           (`x → (√(x+offset))²‑offset`).
        2. Rescaling each cell to its original library size after inversion.
        3. Slightly more aggressive but still safe hyper‑parameters that work
           well on the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, optional
        Number of nearest neighbours for the graph.
        Default: ``max(10, int(0.015 * n_cells))``.
    t : int, optional
        Diffusion power (how many steps to average over).  ``None`` → ``4``.
    n_pca : int, optional
        Number of PCA dimensions for the graph. ``None`` → ``min(80, n_hvg)``.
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
        ``None`` → ``min(5000, int(0.25 * n_genes))``.
    beta_shrink : float, default 0.07
        Strength of the small‑value shrinkage.
    shrink_thresh : float, default 1.0
        Upper bound for values considered “small”.
    blend_alpha : float, default 0.9
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``).
    cumulative : bool, default True
        Use cumulative‑average diffusion (average of 0…t powers) if ``True``.
    offset : float, default 0.5
        Constant added before the √ transform (variance‑stabilising offset).
        ``0.5`` corresponds to the simple √(x+0.5) transform; ``3/8`` would be
        the Anscombe version.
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

    # Convert to dense NumPy array (preserves float64)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------ hyper‑parameter defaults -----------------
    if knn is None:
        knn = max(10, int(0.015 * n_cells))          # a bit denser neighbourhood
    if t is None:
        t = 4                                        # diffusion depth
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(5000, int(0.25 * n_genes))      # up to 25 % of genes
    if n_pca is None:
        n_pca = min(100, n_hvg)                     # a comfortable PCA size

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print(
            "[magic_denoise] hyper‑params → knn:",
            knn,
            "t:",
            t,
            "n_pca:",
            n_pca,
            "decay:",
            decay,
            "n_hvg:",
            n_hvg,
            "beta_shrink:",
            beta_shrink,
            "blend_alpha:",
            blend_alpha,
            "cumulative:",
            cumulative,
        )

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe / simple sqrt)
    # ------------------------------------------------------------------
    # Adding a small constant helps zero‑counts.
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    # Row‑wise sum after the √ transform (≈ √‑library size)
    libsize_sqrt = X_sqrt.sum(axis=1)
    # Guard against empty rows (should not happen for real scRNA‑seq)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # each row now sums to 1

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (graph only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "HVGs for graph")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell affinity graph (graphtools)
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
    diff_op = graph.diff_op        # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data (not only HVGs)
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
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
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse √‑transform  (√ → count)  – the **crucial fix**
    # ------------------------------------------------------------------
    # data currently lives in the √‑normalised space (row‑stochastic).
    # Multiply back the √‑library size to obtain the original √‑values,
    # then invert the sqrt by squaring and subtracting the offset.
    sqrt_est = data * libsize_sqrt[:, None]          # back to √‑space
    counts_est = np.square(sqrt_est) - offset        # ≈ original UMI counts
    np.maximum(counts_est, 0, out=counts_est)       # enforce non‑negativity

    # ------------------------------------------------------------------
    # 8️⃣  Rescale each cell to its *original* library size
    # ------------------------------------------------------------------
    libsize_raw = X_arr.sum(axis=1)                  # true UMI totals per cell
    # Guard against pathological zero‑library cells
    libsize_raw[libsize_raw == 0] = 1.0
    total_est = counts_est.sum(axis=1)
    scale_factors = libsize_raw / (total_est + 1e-12)
    counts_scaled = counts_est * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small values (keeps Poisson low)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage (β={}, thresh={})".format(
                beta_shrink, shrink_thresh))
        counts_scaled = _shrink_small_values_conditional(
            counts_scaled, beta_shrink, shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🔚  Final safety – enforce non‑negativity and return
    # ------------------------------------------------------------------
    np.maximum(counts_scaled, 0, out=counts_scaled)

    return counts_scaled
