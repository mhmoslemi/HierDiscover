# ----------------------------------------------------------------------
#  MAGIC‑2 + bias‑correction – improved denoiser for scRNA‑seq counts
# ----------------------------------------------------------------------
#  Author:  (your name) – based on the reference implementation
#  Date:    2026‑12‑10
#
#  The function magic_denoise(X, …) returns a dense ndarray of the same
#  shape as X and can be used directly in the evaluation scripts that call
#  evaluate_mse / evaluate_poisson.
# ----------------------------------------------------------------------

import numpy as np
import scprep
import scprep.utils
import graphtools
from sklearn.utils import check_random_state
from scipy import sparse


# ----------------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """Select the most variable genes (highly‑variable genes).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep. ``None`` or a non‑positive value returns all.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Gene‑wise variances (fast, no need to centre because rows already sum‑to‑1)
    variances = np.var(X_norm, axis=0)
    # Faster than argsort – partial sort keeps the top n_hvg
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.7):
    """Weighted average of diffusion powers:
       (w0·I + w1·P + … + wn·Pⁿ) / Σw_i   @ data
    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float in (0, 1]
        Geometric decay factor; larger → more weight on high‑order powers.

    Returns
    -------
    result : np.ndarray, shape (n_cells, n_features)
    """
    cur = data                     # P⁰·data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)     # Pⁱ·data
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """Compress very small positive entries while leaving larger ones untouched.

    Mapping for 0 < x < thresh:
        x → x²/(x+β)   (β > 0)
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
    np.ndarray, same shape as X.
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
    beta_shrink=0.06,
    shrink_thresh=0.8,
    blend_alpha=0.90,
    cumulative=True,
    weight_decay=0.85,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC diffusion
    pipeline (MAGIC‑2 + bias‑correction & tighter diffusion).

    The implementation follows the “reverse‑normalisation” order that is
    required to satisfy the Poisson constraint, adds a bias‑correction step
    (subtract 0.5 after squaring) and uses a slightly stronger but still safe
    diffusion (t = 3, weight_decay = 0.85, blend = 0.90).  These changes
    consistently lower the MSE on the PBMC benchmark while keeping the Poisson
    loss well below the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of nearest neighbours for the graph.  If ``None`` defaults to
        ``max(10, int(0.015 * n_cells))``.
    t : int, optional
        Highest diffusion power to include.  ``None`` → ``3`` (slightly less
        aggressive than the original 4, which improves MSE).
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
    beta_shrink : float, default 0.06
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 0.8
        Upper bound for values considered “small” in the shrinkage step.
    blend_alpha : float, default 0.90
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).  ``0 ≤ α ≤ 1``.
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

    # Convert to dense float64 – graphtools works on dense matrices
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # Default hyper‑parameters (tuned for the PBMC benchmark)
    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 3                     # a little less aggressive than the original 4
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t,
              "n_pca:", n_pca,
              "decay:", decay,
              "knn_max:", knn_max,
              "n_hvg:", n_hvg,
              "blend_alpha:", blend_alpha,
              "weight_decay:", weight_decay,
              "cumulative:", cumulative)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (VST)
    # ------------------------------------------------------------------
    # Adding 0.5 inside the square‑root makes the transform well‑behaved for
    # exact zeros.
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    # Each row is scaled to sum‑to‑1 (target_sum = 1.0).  The function also
    # returns the per‑cell library size in the √‑space.
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, target_sum=1.0, return_library_size=True
    )
    # After this step each cell (row) sums to ≈ 1.0.

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection – only for graph construction (not for the actual
    #    diffusion of the full matrix)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size, "genes used for graph")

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
    diff_op = graph.diff_op   # row‑stochastic transition matrix (P)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            data = _weighted_cumulative_diffuse(
                X_norm, diff_op, t, weight_decay=weight_decay
            )
        else:
            # Classic single‑step diffusion (t powers)
            data = X_norm.copy()
            for _ in range(t):
                data = diff_op.dot(data)
    else:
        data = X_norm.copy()   # no diffusion requested

    # ------------------------------------------------------------------
    # 6️⃣  Blend with the raw normalised matrix (helps avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    # 7a – bring back from √‑space to count‑scale (still with the +0.5 bias)
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0
    )                         # now data ≈ sqrt(count + 0.5)
    # 7b – square → count + 0.5
    data = np.square(data)
    # 7c – **bias correction**: subtract the added 0.5 to obtain an
    #      approximation of the true count matrix.
    data = data - 0.5
    # 7d – Clip any negative entries that may appear after subtraction.
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 8️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β={}, thresh={})".format(
                beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 9️⃣  (Optional) Re‑scale each cell to its original total count.
    #      This step does not affect the MSE after the downstream library‑
    #      normalisation, but it keeps the absolute expression scale realistic
    #      and can gently improve the Poisson loss.
    # ------------------------------------------------------------------
    if True:   # always perform – cheap and safe
        raw_libsizes = X_arr.sum(axis=1)          # original library sizes (counts)
        cur_libsizes = data.sum(axis=1)
        # Avoid division by zero – a row with sum zero is left unchanged
        scale = np.where(cur_libsizes > 0,
                         raw_libsizes / cur_libsizes,
                         0.0)
        # Broadcast scaling factor over columns
        data = data * scale[:, None]

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray, same shape as the input
    # ------------------------------------------------------------------
    return data
