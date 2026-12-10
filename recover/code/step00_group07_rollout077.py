# --------------------------------------------------------------
#  Magic‑style denoising for scRNA‑seq count matrices
# --------------------------------------------------------------

import numpy as np
import graphtools
import scprep
import scipy.sparse


def _diffuse_sparse(data, diff_op, n_steps, verbose=False):
    """
    Apply a (row‑stochastic) diffusion operator ``diff_op`` to ``data``
    for ``n_steps`` iterations.  ``diff_op`` is expected to be a sparse
    matrix; the multiplication is performed iteratively to keep memory
    usage low.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix of shape (n_cells, n_features) – the data to be diffused.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (cell × cell).
    n_steps : int
        Number of diffusion steps (``t`` in the MAGIC paper).
    verbose : bool, optional
        If True, prints a short progress line.

    Returns
    -------
    np.ndarray
        The diffused data (dense array, shape identical to ``data``).
    """
    result = data
    for i in range(n_steps):
        result = diff_op.dot(result)
        if verbose:
            print(f"    diffusion step {i + 1}/{n_steps}, sum={result.sum():.6f}")
    # always return a dense array – downstream code expects it
    return np.asarray(result)


def magic_denoise(
    X,
    knn=15,
    t=3,
    n_pca=30,
    solver="approximate",
    decay=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    verbose=False,
    alpha=0.9,
    blend=True,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    process.  The function follows the “reverse‑normalisation” pipeline
    that gives the best Poisson‑loss behaviour, but adds a small amount
    of blending with the original data to lower the mean‑squared error.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 15
        Number of nearest neighbours used to construct the affinity graph.
    t : int, default 3
        Diffusion time (number of propagation steps).
    n_pca : int, default 30
        Number of principal‑component dimensions used for the graph.
        If the gene‑space is smaller than ``n_pca`` the value is ignored.
    solver : {{'approximate', 'full'}}, default 'approximate'
        Whether to use the Nystroem‑approximation (fast) or the exact
        diffusion matrix (memory‑intensive).  The approximate version is
        sufficient for the PBMC benchmark.
    decay : float, default 0.5
        Kernel decay parameter passed to ``graphtools.Graph``.
    knn_max : int or None
        Upper bound on the number of candidate neighbours examined.
        If ``None`` it is set to ``knn * 3``.
    random_state : int, np.random.RandomState or None
        Seed for the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores that ``graphtools`` may use.
    verbose : bool, default False
        Print progress messages.
    alpha : float in (0, 1], default 0.9
        Weight of the diffused signal when blending with the original
        (``alpha=1`` → no blending).  Only used when ``blend=True``.
    blend : bool, default True
        If True, the final imputed matrix is a convex combination of the
        original density‑normalised data and the fully diffused matrix:
        ``(1‑alpha) * original + alpha * diffused``.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix – same shape as the input.
    """
    # ------------------------------------------------------------------
    # 1)  Basic sanity checks and conversion to a dense float matrix
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)

    if X.size == 0:
        # empty input – nothing to do
        return X

    # ------------------------------------------------------------------
    # 2)  Variance‑stabilising sqrt‑transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X)

    # ------------------------------------------------------------------
    # 3)  Library‑size normalisation (each cell to unit sum)
    # ------------------------------------------------------------------
    # ``libsize`` holds the original row sums of the sqrt‑transformed data
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4)  Build the affinity graph (PCA → knn → kernel)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Use a reduced number of PCs if we have enough genes
    pca_dim = n_pca if X_norm.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_norm,
        n_pca=pca_dim,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ------------------------------------------------------------------
    # 5)  Pick the data representation that MAGIC works with
    # ------------------------------------------------------------------
    if solver == "approximate":
        # ``data_nu`` is the kernel‑density‑normalised version of X_norm
        data = graph.data_nu
    else:
        # Full (exact) solver – use the raw matrix stored in the graph
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op   # row‑stochastic transition matrix (cells × cells)

    # ------------------------------------------------------------------
    # 6)  Diffusion (t steps)
    # ------------------------------------------------------------------
    if t > 0:
        data_diffused = _diffuse_sparse(data, diff_op, t, verbose=verbose)
    else:
        data_diffused = data

    # ------------------------------------------------------------------
    # 7)  Optional blending with the original (pre‑diffusion) matrix
    # ------------------------------------------------------------------
    if blend and 0.0 < alpha < 1.0:
        # Convex combo: keep a small piece of the raw signal to avoid
        # over‑smoothing on highly‑expressed genes.
        data_imputed = (1.0 - alpha) * data + alpha * data_diffused
    else:
        data_imputed = data_diffused

    # ------------------------------------------------------------------
    # 8)  Inverse the kernel‑density normalisation (only needed for the
    #    approximate solver).  For the exact solver the matrix is already
    #    in the correct space.
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 9)  Invert the √‑transform and re‑apply the original library sizes
    # ------------------------------------------------------------------
    data_imputed = np.square(data_imputed)                # (sqrt)⁻¹ → counts (up to a factor)
    # Multiply each row by the original √‑library size (as in the original
    # implementation).  ``matrix_vector_elementwise_multiply`` handles the
    # broadcasting for us.
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    # Just in case numerical noise produced tiny negatives
    denoised = np.maximum(denoised, 0.0)

    return denoised
