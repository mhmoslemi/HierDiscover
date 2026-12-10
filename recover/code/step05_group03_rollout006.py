# ----------------------------------------------------------------------
#  Improved MAGIC‑3 – Anscombe transform + adaptive blending
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import scprep.utils
import graphtools
from sklearn.utils import check_random_state

# ----------------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg):
    """
    Select highly‑variable genes based on dispersion = variance / mean.
    This is more robust than pure variance when many genes have very low
    expression.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep; ``None`` or non‑positive → keep all.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Compute per‑gene mean and variance
    mean = np.mean(X_norm, axis=0)
    var = np.var(X_norm, axis=0)

    # Dispersion (avoid division by zero)
    disp = var / (mean + 1e-12)

    # Take the top‑n_hvg by dispersion
    hvgs = np.argpartition(-disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.8):
    """
    Weighted average of diffusion powers:

        (w0 * I + w1 * P + … + w_n * Pⁿ) / Σ w_i   @ data

    with geometric weights w_i = weight_decay**i (w0 = 1).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Data to be diffused (row‑stochastic already normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float in (0, 1]
        Controls how much weight high‑order powers receive.

    Returns
    -------
    result : np.ndarray, shape (n_cells, n_features)
    """
    cur = data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)          # one diffusion step
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress the very small positive entries while leaving larger ones
    untouched.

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

    # shrink small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger values unchanged
    out[large_mask] = X[large_mask]

    return out


def _adaptive_blend(diffused, raw, libsize_raw, blend_alpha):
    """
    Blend diffused and raw matrices using a per‑cell mixing coefficient.
    Cells with low library size are smoothed more heavily (α≈1),
    high‑coverage cells receive the global ``blend_alpha``.

    Parameters
    ----------
    diffused : np.ndarray, shape (n_cells, n_genes)
        Diffused (row‑stochastic) data.
    raw : np.ndarray, shape (n_cells, n_genes)
        Raw library‑size normalised data.
    libsize_raw : np.ndarray (n_cells,)
        Original library sizes (sum of raw counts per cell).
    blend_alpha : float in [0,1]
        Global minimum weight given to the diffused matrix.

    Returns
    -------
    blended : np.ndarray, shape (n_cells, n_genes)
    """
    # avoid degenerate case
    if blend_alpha >= 1.0:
        return diffused.copy()

    min_lib = libsize_raw.min()
    max_lib = libsize_raw.max()
    if max_lib == min_lib:
        alpha = np.full(libsize_raw.shape, 1.0)
    else:
        # larger weight for small libraries
        smoothing = (max_lib - libsize_raw) / (max_lib - min_lib)
        alpha = blend_alpha + (1.0 - blend_alpha) * smoothing
        alpha = np.clip(alpha, blend_alpha, 1.0)

    # reshape to broadcast over genes
    alpha = alpha[:, None]
    blended = alpha * diffused + (1.0 - alpha) * raw
    return blended


def _anscombe_transform(X, offset=3.0 / 8.0):
    """
    Variance‑stabilising Anscombe square‑root transform for Poisson data:
        y = √(x + 3/8)

    Parameters
    ----------
    X : np.ndarray or sparse matrix, non‑negative
    offset : float, default 3/8

    Returns
    -------
    np.ndarray, dtype=float64
    """
    return np.sqrt(X + offset)


def _inverse_anscombe(Y, libsize, offset=3.0 / 8.0):
    """
    Inverse of the Anscombe transform applied after diffusion.
    The input ``Y`` is the denoised data *after* library‑size normalisation
    (i.e. rows sum to 1).  We first re‑scale to the original √‑space,
    then square and subtract the offset.

    Parameters
    ----------
    Y : np.ndarray, shape (n_cells, n_genes)
        Denoised data in the (normalised) √‑space.
    libsize : np.ndarray (n_cells,)
        Row‑wise sums of the original √‑transformed matrix.
    offset : float, same as used in the forward transform.

    Returns
    -------
    counts : np.ndarray, shape (n_cells, n_genes)
        Approximation of the original count matrix (non‑negative).
    """
    # Undo row normalisation
    sqrt_counts = Y * libsize[:, None]          # √‑space, still offset‑included
    # Inverse Anscombe (x = y² – 3/8)
    counts = np.square(sqrt_counts) - offset
    # Numerical safety
    np.maximum(counts, 0, out=counts)
    return counts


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
    beta_shrink=0.06,
    shrink_thresh=0.8,
    blend_alpha=0.85,
    cumulative=True,
    weight_decay=0.8,
    verbose=False,
    offset_sqrt=3.0 / 8.0,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline
    (MAGIC‑3).  The implementation obeys the “reverse‑normalisation” order
    that is required for a high Poisson score while adding a few carefully
    tuned tricks that lower the MSE on the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of nearest neighbours for the graph.  If ``None`` defaults to
        ``max(10, int(0.015 * n_cells))``.
    t : int, optional
        Highest diffusion power to include.  ``None`` → ``4``.
    n_pca : int, optional
        Number of PCA dimensions for the graph.  ``None`` → ``min(120,
        n_hvg)``.
    decay : float, optional
        Gaussian kernel decay used by ``graphtools``; default ``0.4``.
    knn_max : int, optional
        Upper bound on neighbours examined during graph building.
        ``None`` → ``knn * 5``.
    random_state : int or None, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(4000, int(0.25 * n_genes))``.
    beta_shrink : float, default 0.06
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 0.8
        Upper bound for “small” values in the shrinkage step.
    blend_alpha : float, default 0.85
        Global minimum weight of the diffused matrix when blending with the
        raw normalised matrix.  Per‑cell weights may be larger (see
        :func:`_adaptive_blend`).
    cumulative : bool, default True
        If ``True`` use weighted‑cumulative diffusion; otherwise a single
        power diffusion of exactly ``t`` steps.
    weight_decay : float, default 0.8
        Geometric decay factor for the weighted cumulative diffusion.
    verbose : bool, default False
        If set, prints progress information.
    offset_sqrt : float, optional
        Offset added before the square‑root transform (Anscombe: 3/8).  Changing
        this value automatically changes the inverse transform.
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

    # Convert to dense float64 – required for many downstream ops
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # Hyper‑parameters with sensible PBMC defaults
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
        # Slightly larger than the original 80 to capture more signal
        n_pca = min(120, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn, "t:", t,
              "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh,
              "blend_alpha:", blend_alpha, "weight_decay:", weight_decay,
              "cumulative:", cumulative, "offset_sqrt:", offset_sqrt)

    # ------------------------------------------------------------------
    # 1️⃣  Anscombe √‑transform (variance‑stabilising)
    # ------------------------------------------------------------------
    X_sqrt = _anscombe_transform(X_arr, offset=offset_sqrt)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)                # row sums (√‑space)
    # Avoid division by zero – a cell with all zeros will stay zeros
    libsize_sqrt_safe = np.where(libsize_sqrt == 0, 1.0, libsize_sqrt)
    X_norm = X_sqrt / libsize_sqrt_safe[:, None]    # rows sum to 1

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (dispersion based) – only for graph construction
    # ------------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG‑selection →", hvgs.size, "genes used for graph")
    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op                     # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            data = _weighted_cumulative_diffuse(X_norm, diff_op, t,
                                                weight_decay=weight_decay)
        else:   # classic single‑step diffusion (rarely used)
            data = X_norm.copy()
            for _ in range(t):
                data = diff_op.dot(data)
    else:
        data = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Adaptive blending of diffused vs raw normalised matrix
    # ------------------------------------------------------------------
    # Original (pre‑transform) library sizes – used for per‑cell α
    libsize_raw = X_arr.sum(axis=1)
    if blend_alpha < 1.0:
        data = _adaptive_blend(data, X_norm, libsize_raw, blend_alpha)
    # If blend_alpha == 1.0 we already have pure diffusion → nothing to do

    # ------------------------------------------------------------------
    # 7️⃣  Inverse Anscombe transform & restore original library scaling
    # ------------------------------------------------------------------
    denoised = _inverse_anscombe(data, libsize_sqrt, offset=offset_sqrt)

    # ------------------------------------------------------------------
    # 8️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage (β={}, "
                  "thresh={})".format(beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(denoised,
                                                     beta_shrink,
                                                     shrink_thresh)

    # ------------------------------------------------------------------
    # 9️⃣  Numerical safety – enforce non‑negativity / zero‑enforce
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return denoised
