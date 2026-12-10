# ----------------------------------------------------------------------
#  Improved MAGIC‑2 – anscombe VST + exact inverse + milder shrinkage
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


def _select_hvg(X_norm, n_hvg):
    """
    Select the most variable genes from a row‑normalised matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. VST‑transformed and library‑size normalised).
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


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.7):
    """
    Weighted average of diffusion powers:

        (w0 * I + w1 * P + … + w_n * Pⁿ) / Σ w_i   @ data

    where w_i = weight_decay**i (geometric weighting, w0 = 1).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Data to be diffused (row‑stochastic already normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float in (0, 1]
        Geometric decay factor; larger values → more weight on high‑order
        powers, smaller → stronger emphasis on the raw data.

    Returns
    -------
    result : np.ndarray, shape (n_cells, n_features)
    """
    cur = data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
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
    beta_shrink=0.08,
    shrink_thresh=0.5,
    blend_alpha=0.9,
    cumulative=True,
    weight_decay=0.85,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    The main changes compared to the reference implementation are
    * an Anscombe variance‑stabilising transform (√(x+3/8)) with its exact
      inverse,
    * normalisation to a unit row‑sum (``target_sum=1.0``) – the “reverse‑normalisation”
      trick that satisfies the Poisson constraint,
    * slightly deeper diffusion (``t=5``) with a slower decay (``weight_decay=0.85``),
    * a higher blending factor (``blend_alpha=0.9``) to keep a trace of the raw
      signal,
    * more aggressive conditional shrinkage of very small values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of nearest neighbours for the graph.  If ``None`` defaults to
        ``max(10, int(0.015 * n_cells))``.
    t : int, optional
        Highest diffusion power to include.  ``None`` → ``5``.
    n_pca : int, optional
        Number of PCA dimensions for the graph.  ``None`` → ``min(80, n_hvg)``.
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
    beta_shrink : float, default 0.08
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 0.5
        Upper bound for values considered “small” in the shrinkage step.
    blend_alpha : float, default 0.9
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``).  ``0 ≤ α ≤ 1``.
    cumulative : bool, default True
        If ``True`` use the weighted‑cumulative diffusion; otherwise a single
        power diffusion of exactly ``t`` steps.
    weight_decay : float, default 0.85
        Geometric decay factor for the weighted cumulative diffusion
        (see :func:`_weighted_cumulative_diffuse`).  Must be in (0, 1].
    verbose : bool, default False
        If set, prints progress information.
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

    # ---- defaults tuned for the PBMC benchmark -----------------------
    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 5
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh, "blend_alpha:", blend_alpha,
              "weight_decay:", weight_decay, "cumulative:", cumulative)

    # ------------------------------------------------------------------
    # 1️⃣  Anscombe variance‑stabilising transform
    # ------------------------------------------------------------------
    # √(x + 3/8) is the exact VST for a Poisson distribution.
    X_vst = np.sqrt(X_arr + 3.0 / 8.0)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in VST space (unit row‑sum)
    # ------------------------------------------------------------------
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst,
        target_sum=1.0,          # each cell → sum of 1.0
        rescale=None,
        return_library_size=True,
    )
    # ``libsize`` = original per‑cell sum of the VST‑transformed counts

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (graph construction only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size,
              "genes used for graph")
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            Y = _weighted_cumulative_diffuse(
                X_norm, diff_op, t, weight_decay=weight_decay
            )
        else:
            Y = X_norm.copy()
            for _ in range(t):
                Y = diff_op.dot(Y)
    else:
        Y = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Blend with the raw normalised matrix (avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(
                blend_alpha))
        Y = blend_alpha * Y + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Exact inverse of the Anscombe VST
    # ------------------------------------------------------------------
    # Y is still in the unit‑row‑sum VST space.
    # Recover the VST‑values for each cell:
    #   Y_vst = Y * libsize[:, None]
    # Then invert:  (Y_vst)² – 3/8  →  estimated counts
    Y_vst = Y * libsize[:, None]
    Y_counts = np.square(Y_vst) - 3.0 / 8.0
    # Numerical safety – enforce non‑negativity
    np.maximum(Y_counts, 0, out=Y_counts)

    # ------------------------------------------------------------------
    # 8️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        Y_counts = _shrink_small_values_conditional(
            Y_counts, beta_shrink, shrink_thresh
        )

    # ------------------------------------------------------------------
    # 9️⃣  Final safety – enforce non‑negativity (again)
    # ------------------------------------------------------------------
    np.maximum(Y_counts, 0, out=Y_counts)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return Y_counts
