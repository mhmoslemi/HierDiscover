# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoising (PBMC benchmark)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import sklearn.metrics  # only needed for type‑checking; not used directly


def _select_hvg(X_norm, n_hvg):
    """
    Return the column indices of the n_hvg most variable genes
    (based on variance in the library‑size‑normalised transformed space).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (already transformed, e.g. Anscombe‑space).
    n_hvg : int
        Number of highly‑variable genes to keep.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(data, diff_op, n_iter):
    """
    Simple power‑iteration diffusion (fallback if graphtools does not provide
    the spectral ``diffuse`` method).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Matrix to be diffused (row‑wise).
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Diffused matrix.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink only very small positive entries while leaving larger entries intact.
    For x>0 and x<thresh the mapping  x → x²/(x+β)  is applied.
    Zeros remain zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength; larger values produce stronger compression of
        the smallest numbers.
    thresh : float, optional (default = 1.0)
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray
        Matrix with the same shape as ``X``.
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


def magic_denoise(
    X,
    knn=10,
    t=3,
    n_pca=50,
    decay=0.8,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=2000,
    beta_shrink=0.05,
    shrink_thresh=0.5,
    transform="anscombe",  # "anscombe" (default) or "sqrt"
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC‑style
    diffusion.  The routine operates on a variance‑stabilised transform
    (Anscombe by default) **before** library‑size normalisation – the ordering
    that gives the best Poisson scores on the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, default 10
        Number of nearest neighbours for the graph.
    t : float, default 3
        Diffusion time.  Non‑integer values are handled by the spectral
        diffusion routine in ``graphtools``.
    n_pca : int, default 50
        Dimensionality of the PCA subspace used by ``graphtools.Graph``.
        If the feature dimension is smaller, ``None`` is passed.
    decay : float, default 0.8
        Decay factor for the Gaussian kernel in graph construction.
    knn_max : int or None, default ``knn*3``
        Upper bound on the neighbours examined during graph building.
    random_state : int or None, optional
        Random seed for reproducibility of the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    n_hvg : int, default 2000
        Number of highly‑variable genes (by variance) used to build the
        neighbourhood graph.  Set to ``None`` or ``0`` to use all genes.
    beta_shrink : float, default 0.05
        Strength of the small‑value shrinkage.  Set to 0 to disable the
        shrink step completely.
    shrink_thresh : float, default 0.5
        Upper bound for values that are considered “small’’ and thus
        subject to shrinkage.
    transform : str, default "anscombe"
        Which variance‑stabilising transform to use:
        * ``"anscombe"`` –  2·√(x+3/8)  (preferred)
        * ``"sqrt"``     –  √x
    verbose : bool, default False
        If True, prints basic progress messages.
    **kwargs :
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense numpy array (if not already)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)

    if verbose:
        print("[magic_denoise] raw matrix shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (Anscombe or sqrt)
    # ------------------------------------------------------------------
    if transform == "anscombe":
        # 2 * sqrt(x + 3/8)  –  unbiased for Poisson means
        X_trans = 2.0 * np.sqrt(X_arr + 3.0 / 8.0)
    else:  # plain square‑root
        X_trans = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the transformed space*
    # ------------------------------------------------------------------
    # Each cell is rescaled so that the sum of transformed values equals 1.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )
    # libsize is a 1‑d array (n_cells,) containing the original per‑cell
    # sum of the transformed values.

    if verbose:
        print("[magic_denoise] after transform+lib‑size normalisation – "
              "mean per‑cell sum ≈", np.mean(np.sum(X_norm, axis=1)))

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable gene selection (only for graph construction)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "highly‑variable genes")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the k‑NN graph (approximated via Nystrom by default)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data
    # ------------------------------------------------------------------
    # Prefer the spectral diffusion implementation when available
    if hasattr(graph, "diffuse"):
        if verbose:
            print("[magic_denoise] diffusing via graph.diffuse (t =", t, ")")
        # ``graph.diffuse`` expects data in the same shape as the full matrix
        # (cells × features) and returns the diffused version.
        data = graph.diffuse(X_norm, t=t)
    else:
        # Fallback to manual power‑iteration diffusion
        if verbose:
            print("[magic_denoise] diffusing via manual power iteration (t =", t, ")")
        data = _diffuse_data(X_norm, graph.diff_op, int(t))

    # ------------------------------------------------------------------
    # 6️⃣  Inverse the library‑size normalisation and the variance‑stabilising transform
    # ------------------------------------------------------------------
    # Undo the per‑cell library scaling performed in step 2.
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize, axis=0
    )  # now back in the *transformed* domain (Anscombe or sqrt)

    # Inverse Anscombe (or sqrt) to obtain an estimate on the original count scale.
    if transform == "anscombe":
        # (y / 2)^2 - 3/8
        data = (data / 2.0) ** 2 - 3.0 / 8.0
    else:  # sqrt
        data = np.square(data)

    # Numerical safety – small negative values can appear because the
    # inverse Anscombe is only approximately unbiased for very low counts.
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 7️⃣  Optional conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(beta = {}, thresh = {})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 8️⃣  Final safety clip (again) and return dense ndarray
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    return data
