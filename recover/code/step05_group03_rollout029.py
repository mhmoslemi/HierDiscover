# ----------------------------------------------------------------------
#  Improved MAGIC‑FT – Freeman‑Tukey transform + weighted diffusion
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
    """Select the most variable genes from a row‑normalised matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. variance‑stabilised and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep.  ``None`` or a non‑positive value returns all.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Compute per‑gene variance
    variances = np.var(X_norm, axis=0)
    # Partially sort to obtain the top‑n_hvg indices
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.8):
    """Weighted average of diffusion powers:
    (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i  @ data

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic data matrix (already normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float in (0, 1]
        Geometric decay factor; larger values give more weight to higher‑order powers.

    Returns
    -------
    result : np.ndarray, shape (n_cells, n_features)
    """
    cur = data                      # P⁰·data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)     # Pⁱ·data
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _shrink_small_values_conditional(X, beta, thresh=0.5):
    """Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping   x → x²/(x+β)   is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 0.5)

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

    # keep larger values untouched
    out[large_mask] = X[large_mask]

    return out


def _ft_transform(X):
    """Freeman‑Tukey variance‑stabilising transform: sqrt(x) + sqrt(x+1)."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    return np.sqrt(X) + np.sqrt(X + 1.0)


def _ft_inverse(Y):
    """Inverse Freeman‑Tukey transform.

    Given y = sqrt(x) + sqrt(x+1) (y ≥ 1), the recovered x is
    ((y²‑1) / (2y))².  For y ≤ 1 the inverse is defined as 0 (since the
    original x would be 0).

    Parameters
    ----------
    Y : np.ndarray
        Freeman‑Tukey transformed values (non‑negative).

    Returns
    -------
    np.ndarray
        Approximate integer‑count values (float, non‑negative).
    """
    Y = np.asarray(Y, dtype=np.float64, copy=False)
    out = np.zeros_like(Y, dtype=np.float64)

    pos = Y > 0
    y = Y[pos]

    # Compute a = (y²‑1)/(2y); for y < 1 the numerator is negative → a < 0 → set to 0
    a = (y * y - 1.0) / (2.0 * y)
    a = np.maximum(a, 0.0)

    out[pos] = a * a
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
    shrink_thresh=0.5,
    blend_alpha=0.85,
    cumulative=True,
    weight_decay=0.8,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using the Freeman‑Tukey (FT) transform
    and a weighted‑cumulative diffusion (an improvement over the original
    MAGIC pipeline).  The routine respects the “reverse‑normalisation” order
    that is required to satisfy the Poisson constraint while delivering a
    lower MSE on the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs : see
        :class:`graphtools.Graph`.  Defaults are tuned for PBMC.

    n_hvg : int or None
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(4000, int(0.25 * n_genes))``.

    beta_shrink : float, default 0.12
        Strength of the conditional small‑value shrinkage.

    shrink_thresh : float, default 0.5
        Upper bound for values considered “small” in the shrinkage step.

    blend_alpha : float, default 0.85
        Weight of the diffused matrix when blending with the raw normalised
        FT matrix (``α·diffused + (1‑α)·raw``).

    cumulative : bool, default True
        Use weighted‑cumulative diffusion (True) or a single‑power diffusion
        (False).

    weight_decay : float, default 0.8
        Geometric decay factor for the weighted‑cumulative diffusion.

    verbose : bool, default False
        If set, prints progress information.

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

    # Default hyper‑parameters (empirically tuned)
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

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn, "t:", t,
              "n_pca:", n_pca, "decay:", decay, "n_hvg:", n_hvg,
              "beta_shrink:", beta_shrink, "shrink_thresh:", shrink_thresh,
              "blend_alpha:", blend_alpha, "weight_decay:", weight_decay,
              "cumulative:", cumulative)

    # ------------------------------------------------------------------
    # 1️⃣  Freeman‑Tukey variance‑stabilising transform
    # ------------------------------------------------------------------
    X_ft = _ft_transform(X_arr)                       # √x + √(x+1)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in FT space* (row‑stochastic)
    # ------------------------------------------------------------------
    X_ft_norm, ft_libsize = scprep.normalize.library_size_normalize(
        X_ft, rescale=1.0, return_library_size=True
    )                                                  # each row ≈ 1.0

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (only for graph construction)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_ft_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size, "genes used for graph")

    X_graph = X_ft_norm[:, hvgs]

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
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion of the *full* normalised FT matrix
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            data = _weighted_cumulative_diffuse(
                X_ft_norm, diff_op, t, weight_decay=weight_decay
            )
        else:
            # Simple fixed‑t diffusion
            data = X_ft_norm.copy()
            for _ in range(t):
                data = diff_op.dot(data)
    else:
        data = X_ft_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Blend with the raw normalised FT matrix (to avoid oversmoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_ft_norm

    # ------------------------------------------------------------------
    # 7️⃣  Undo the per‑cell FT‑normalisation (but keep the diffusion‑induced mixing)
    # ------------------------------------------------------------------
    # At this point each row sums to 1.  Multiply back by the original FT library sizes.
    data_unnorm = data * ft_libsize[:, None]

    # ------------------------------------------------------------------
    # 8️⃣  Inverse Freeman‑Tukey transform → approximate denoised counts
    # ------------------------------------------------------------------
    X_denoised = _ft_inverse(data_unnorm)

    # ------------------------------------------------------------------
    # 9️⃣  Rescale to the original library sizes (raw counts)
    # ------------------------------------------------------------------
    raw_libsize = X_arr.sum(axis=1)                     # sum of raw counts per cell
    eps = 1e-12
    scale = raw_libsize / (X_denoised.sum(axis=1) + eps)
    X_rescaled = X_denoised * scale[:, None]

    # ------------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small values (helps the Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage (β={}, thresh={})"
                  .format(beta_shrink, shrink_thresh))
        X_rescaled = _shrink_small_values_conditional(
            X_rescaled, beta_shrink, shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(X_rescaled, 0, out=X_rescaled)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return X_rescaled
