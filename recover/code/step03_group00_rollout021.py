# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark)
# --------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state

# --------------------------------------------------------------
#  Helper functions
# --------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """Select the `n_hvg` most‑variable genes from a **row‑normalised** matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of highly‑variable genes to retain.  If ``None`` or larger than
        the number of genes, all genes are kept.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(data, diff_op, n_iter):
    """Apply the diffusion operator `diff_op` repeatedly.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Matrix to be diffused (row‑wise).
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix (output of ``graphtools.Graph``).
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Diffused matrix.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """Compress very small positive entries while leaving larger ones untouched.

    For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray (non‑negative)
        Input matrix (cells × genes).
    beta : float
        Shrinkage strength; larger values give stronger compression.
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


# --------------------------------------------------------------
#  Main denoising function
# --------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    n_hvg=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    beta_shrink=0.05,
    shrink_thresh=0.8,
    blend_alpha=0.6,
    offset=0.5,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.

    The implementation follows the “reverse‑normalisation” idea that
    diffusion should be performed **before** any library‑size scaling is
    reapplied.  The key changes over the previous version are:

    * correct inverse √‑transform (multiply by the √‑library size *before*
      squaring and subtract the pseudo‑count),
    * milder diffusion (default ``t=2``),
    * slightly larger neighbour count,
    * a more conservative blend between raw‑normalised and diffused data,
    * default HVG selection that focuses on the most informative genes,
    * a tiny tweak to the small‑value shrinkage defaults.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, optional
        Number of nearest neighbours for the graph.  If ``None`` a sensible
        default (``max(10, int(0.02 * n_cells))``) is chosen.
    t : int, optional
        Diffusion power (how many times the transition matrix is applied).
        ``None`` → ``2``.
    n_hvg : int, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(2000, int(0.15 * n_genes))``.
    n_pca : int, optional
        Number of PCA dimensions for the graph; ``None`` → ``min(30, n_hvg)``.
    decay : float, optional
        Gaussian‑kernel decay in graph construction; default ``0.5``.
    knn_max : int, optional
        Upper bound on the neighbours examined during graph building.
        ``None`` → ``knn * 3``.
    random_state : int or ``None``, optional
        Random seed for reproducibility of the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    beta_shrink : float, default 0.05
        Strength of the small‑value shrinkage (see
        ``_shrink_small_values_conditional``).  Set to ``0`` to disable.
    shrink_thresh : float, default 0.8
        Upper bound for values considered “small”.
    blend_alpha : float, default 0.6
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``alpha * diffused + (1‑alpha) * raw``).  ``0 ≤ alpha ≤ 1``.
    offset : float, default 0.5
        Pseudo‑count added before the √‑transform and later subtracted after
        squaring.  ``0.5`` is the standard variance‑stabilising offset for Poisson
        data.
    verbose : bool, default ``False``
        If ``True`` prints progress messages.
    **kwargs :
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ----------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float64 (most steps need dense matrices)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if knn is None:
        knn = max(10, int(0.02 * n_cells))           # ~2 % of cells, at least 10
    if t is None:
        t = 2                                         # milder diffusion
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(2000, int(0.15 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] params – knn:", knn, "t:", t,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "decay:", decay, "blend_alpha:", blend_alpha)

    # ----------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform (add pseudo‑count)
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset)

    # ----------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space*
    # ----------------------------------------------------------
    # Each row will sum to 1.0 after this step; ``libsize`` stores the original
    # row sums of the √‑transformed data.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ----------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (for graph construction only)
    # ----------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG count:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph with graphtools
    # ----------------------------------------------------------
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

    # ----------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data (not only the HVGs)
    # ----------------------------------------------------------
    data = X_norm
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ----------------------------------------------------------
    # 6️⃣  Blend with the raw normalised matrix (avoid over‑smoothing)
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α={}) with raw".format(blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 7️⃣  Inverse √‑transform (correct order) and restore original scale
    # ----------------------------------------------------------
    # 1. Undo library‑size normalisation by multiplying with the original √‑library size.
    #    This brings us back to the √‑space of the original counts.
    data = data * libsize[:, None]

    # 2. Square to invert the √‑transform, then subtract the pseudo‑count that was added
    #    before the √‑transform.
    data = np.square(data) - offset

    # ----------------------------------------------------------
    # 8️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 9️⃣  Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 🔚  Return dense ndarray of the same shape as the input
    # ----------------------------------------------------------
    return data
