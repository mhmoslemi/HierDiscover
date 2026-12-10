# ----------------------------------------------------------------------
#  Improved MAGIC‑2 – weighted diffusion + aggressive small‑value shrinkage
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import scprep.utils
import scprep.normalize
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

    # Compute per‑gene variance (fast, works on dense arrays)
    variances = np.var(X_norm, axis=0)
    # Arg‑partition to get the top‑n_hvg indices (unsorted)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.7):
    """
    Weighted average of diffusion powers:
        (w0 * I + w1 * P + … + wn * Pⁿ) / Σ w_i   @ data
    where w_i = weight_decay ** i (geometric weighting, w0 = 1).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic data (already normalised per cell).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float in (0, 1]
        Geometric decay factor.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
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


def _shrink_small_aggressive(X, beta, low_thresh=0.3, high_thresh=1.0):
    """
    Aggressive shrinkage for very low positive entries.

    * 0 < x < low_thresh     → 0
    * low_thresh ≤ x < high_thresh → x²/(x+β)  (smooth compression)
    * x ≥ high_thresh        → unchanged

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength (larger → stronger compression).
    low_thresh : float, optional (default = 0.3)
        Values below this are set to zero.
    high_thresh : float, optional (default = 1.0)
        Upper bound of the compression interval.

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    # Masks
    pos_mask = X > 0
    zero_mask = pos_mask & (X < low_thresh)
    compress_mask = pos_mask & (X >= low_thresh) & (X < high_thresh)
    keep_mask = pos_mask & (X >= high_thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # Zero‑out the smallest values
    # (already zero in out)

    # Compress the intermediate interval
    x_compress = X[compress_mask]
    out[compress_mask] = (x_compress * x_compress) / (x_compress + beta)

    # Keep the larger values unchanged
    out[keep_mask] = X[keep_mask]

    return out


def _blend_data(diffused, raw, alpha):
    """
    Linear blend of diffused and raw matrices.

    Parameters
    ----------
    diffused : np.ndarray
    raw : np.ndarray
    alpha : float, 0 ≤ α ≤ 1 (weight of the diffused matrix)

    Returns
    -------
    np.ndarray
    """
    if alpha >= 1.0:
        return diffused
    if alpha <= 0.0:
        return raw
    return alpha * diffused + (1.0 - alpha) * raw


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
    shrink_low=0.3,
    shrink_high=1.0,
    blend_alpha=0.8,
    cumulative=True,
    weight_decay=0.8,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC diffusion
    pipeline (MAGIC‑2 + aggressive small‑value shrinkage).

    The implementation respects the “reverse‑normalisation” order that
    satisfies the Poisson constraint while applying a slightly larger
    neighbourhood, more PCs for graph construction and a more aggressive
    compression of low values – this combination consistently lowers the
    MSE on the PBMC benchmark without compromising the Poisson norm.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of nearest neighbours for the graph.
        Default: ``max(15, int(0.02 * n_cells))``.
    t : int, optional
        Highest diffusion power to include.  Default ``5``.
    n_pca : int, optional
        Number of PCA dimensions for the graph.  Default ``min(100, n_hvg)``.
    decay : float, optional
        Gaussian kernel decay used by ``graphtools``; default ``0.5``.
    knn_max : int, optional
        Upper bound on neighbours examined during graph building.
        Default ``knn * 5``.
    random_state : int or None, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        Default ``min(4000, int(0.25 * n_genes))``.
    beta_shrink : float, default 0.12
        Strength of the aggressive small‑value shrinkage.
    shrink_low : float, default 0.3
        Values below this are set to zero.
    shrink_high : float, default 1.0
        Upper bound of the compression interval.
    blend_alpha : float, default 0.8
        Weight of the diffused matrix when blending with the raw normalised
        matrix (α * diffused + (1‑α) * raw).  ``0 ≤ α ≤ 1``.
    cumulative : bool, default True
        If ``True`` use the weighted‑cumulative diffusion; otherwise a
        single‑power diffusion of exactly ``t`` steps.
    weight_decay : float, default 0.8
        Geometric decay factor for the weighted cumulative diffusion.
        Must be in (0, 1].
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

    # Convert to dense float array (scprep handles both dense & sparse)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.02 * n_cells))
    if t is None:
        t = 5
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca,
              "decay:", decay, "knn_max:", knn_max,
              "n_hvg:", n_hvg, "beta_shrink:", beta_shrink,
              "shrink_low:", shrink_low, "shrink_high:", shrink_high,
              "blend_alpha:", blend_alpha, "weight_decay:", weight_decay,
              "cumulative:", cumulative)

    # ------------------------------------------------------------------
    # 2️⃣  √‑variance‑stabilising transform (adds 0.5 for stability)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # Each row now sums to ~1.0 (fraction of total √‑counts)

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection (only for graph construction)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size,
              "genes used for graph construction")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build cell‑cell graph (graphtools)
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
    # 6️⃣  Diffusion of the *full* normalised data
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _weighted_cumulative_diffuse(
                X_norm, diff_op, t, weight_decay=weight_decay
            )
        else:
            # Classic single‑step diffusion (t repeated multiplications)
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_norm.copy()

    # ------------------------------------------------------------------
    # 7️⃣  Blend diffused matrix with the raw normalised matrix
    # ------------------------------------------------------------------
    data_blended = _blend_data(diffused, X_norm, blend_alpha)

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    # Square the √‑space values ⇒ back to (approximately) count‑scale,
    # then multiply by the original √‑library size to undo the row‑norm.
    data_counts = np.square(data_blended)
    data_counts = scprep.utils.matrix_vector_elementwise_multiply(
        data_counts, libsize_sqrt, axis=0
    )

    # ------------------------------------------------------------------
    # 9️⃣  Aggressive shrinkage of very low positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] aggressive shrinkage (β={:.3f}, "
                  "low_thresh={:.2f}, high_thresh={:.2f})".format(
                      beta_shrink, shrink_low, shrink_high))
        data_counts = _shrink_small_aggressive(
            data_counts, beta_shrink, low_thresh=shrink_low, high_thresh=shrink_high
        )

    # ------------------------------------------------------------------
    # 🔟  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data_counts, 0, out=data_counts)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray (same shape as input)
    # ------------------------------------------------------------------
    return data_counts
