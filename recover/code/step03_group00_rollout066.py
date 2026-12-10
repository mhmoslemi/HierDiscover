# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark)
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state

# ----------------------------------------------------------------------
#  Helper functions
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Select the `n_hvg` most‑variable genes from a **row‑normalised** matrix.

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
    # ``np.argpartition`` is O(n) – retrieve the top‑n indices quickly
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(data, diff_op, n_iter):
    """
    Apply the diffusion operator `n_iter` times.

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
    """
    Compress very small positive entries while leaving larger ones untouched.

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


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=3,
    n_pca=None,
    decay=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    beta_shrink=None,
    shrink_thresh=1.0,
    blend_alpha=0.9,
    scale_power=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline with *exact* reverse‑normalisation.

    The implementation follows the “reverse‑normalisation” idea that
    diffusion should be performed **before** any library‑size scaling is
    reapplied.  It also adds a lightweight blend between the raw and the
    diffused matrix and a data‑driven conditional shrinkage that protects the
    Poisson loss.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, optional
        Number of nearest neighbours for the graph.  If ``None`` a sensible
        default (``max(5, int(0.02 * n_cells))``) is chosen.
    t : int, optional
        Diffusion power (how many times the transition matrix is applied).
        ``None`` → ``3``.
    n_pca : int, optional
        Number of PCA dimensions for the graph; ``None`` → ``min(50,
        n_hvg)``.
    decay : float, optional
        Gaussian‑kernel decay in graph construction; default ``0.5``.
    knn_max : int, optional
        Upper bound on the neighbours examined during graph building.
        ``None`` → ``knn * 3``.
    random_state : int or ``None``, optional
        Random seed for reproducibility of the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    n_hvg : int, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(4000, int(0.30 * n_genes))``.
    beta_shrink : float or ``None``, optional
        Strength of the small‑value shrinkage (see
        ``_shrink_small_values_conditional``).  If ``None`` the value is
        estimated from the data (median of values < ``shrink_thresh``).
    shrink_thresh : float, default 1.0
        Upper bound for values considered “small” by the shrinkage step.
    blend_alpha : float, default 0.9
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``).  ``0 ≤ α ≤ 1``.
    scale_power : int, default 2
        Power to which the original library‑size factor is raised when
        inverting the √‑transform.
        * ``1`` → multiply by ``libsize_sqrt`` (classic MAGIC).
        * ``2`` → multiply by ``libsize_sqrt ** 2`` (exact reverse‑normalisation).
    verbose : bool, default ``False``
        If ``True`` prints progress messages.
    **kwargs :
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
        knn = max(5, min(50, int(0.02 * n_cells)))   # 2 % of cells, capped
    if t is None:
        t = 3
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.30 * n_genes))      # a bit more HVGs than baseline
    if n_pca is None:
        n_pca = min(50, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print(
            "[magic_denoise] hyper‑params – knn:", knn,
            "t:", t, "n_pca:", n_pca,
            "decay:", decay, "n_hvg:", n_hvg,
            "blend_alpha:", blend_alpha, "scale_power:", scale_power
        )

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform (+ tiny offset)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    # Each row now sums to 1.0
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (used *only* for graph building)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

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
    data = X_norm
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Blend with the raw normalised matrix (avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    data = np.square(data)   # (√‑space) → count‑scale (still normalised)

    if scale_power == 1:
        # classic MAGIC: multiply by the original √‑library size
        data = data * libsize_sqrt[:, None]
    elif scale_power == 2:
        # exact reverse‑normalisation – multiply by (√‑library size)²
        libsize_sq = libsize_sqrt ** 2
        data = data * libsize_sq[:, None]
    else:
        raise ValueError("scale_power must be 1 or 2")

    # ------------------------------------------------------------------
    # 8️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink is None:
        # data‑driven estimate – median of the “small’’ entries
        mask_small = (data > 0) & (data < shrink_thresh)
        if np.any(mask_small):
            beta_shrink = np.median(data[mask_small])
        else:
            beta_shrink = 0.08   # fallback to the original default
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage (β={})".format(beta_shrink))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 9️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray matching the input shape
    # ------------------------------------------------------------------
    return data
