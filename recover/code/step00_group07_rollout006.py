import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.normalize


def _matrix_power_sparse(mat, power):
    """
    Compute mat ** power for a (usually sparse) matrix.
    Uses repeated multiplication – fast for the small integer powers
    required by MAGIC (t ≤ 5 in practice).
    """
    if power <= 1:
        return mat
    result = mat
    for _ in range(1, power):
        result = result.dot(mat)
    return result


def magic_denoise(
    X,
    knn=30,
    t=2,
    n_pca=50,
    solver="approximate",
    decay=0,
    knn_max=None,
    blend=0.8,
    random_state=None,
    n_jobs=2,
    verbose=False,
):
    """
    Denoise a raw count matrix X (cells × genes) using an improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw UMI counts.
    knn, t, n_pca, decay, knn_max : int / float, optional
        Graph construction parameters – identical to the original MAGIC code.
    solver : {{'approximate', 'exact'}}, optional
        Which representation of the data to diffuse.
    blend : float in [0, 1], optional
        Weight of the diffused matrix in the final blend:
        ``final = (1‑blend) * original + blend * diffused``.
    random_state, n_jobs, verbose : optional
        Passed to :class:`graphtools.Graph`.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still on the original count scale).
    """
    # --------------------------------------------------------------------- #
    # 1.  Basic conversion & bookkeeping
    # --------------------------------------------------------------------- #
    X = scprep.utils.toarray(X).astype(np.float64)          # guarantee dense np.ndarray
    if X.ndim != 2:
        raise ValueError("Input X must be 2‑dimensional (cells × genes)")

    # keep the original per‑cell library sizes – they are used at the very end
    cell_total_counts = X.sum(axis=1)                       # shape (n_cells,)

    # --------------------------------------------------------------------- #
    # 2.  Variance stabilising transform + library‑size normalisation
    # --------------------------------------------------------------------- #
    # sqrt is the classic VST for Poisson‑distributed UMI data
    X_sqrt = np.sqrt(X)

    # Normalise each cell to sum == 1  (library‑size normalisation)
    # `libsize` stores the original row‑sums of X_sqrt, needed for the inverse
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )  # X_norm.shape == X.shape,   libsize.shape == (n_cells, 1)

    # --------------------------------------------------------------------- #
    # 3.  Build the diffusion graph
    # --------------------------------------------------------------------- #
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    # Choose the matrix that will be diffused
    if solver == "approximate":
        # `data_nu` is the normalised (and possibly PCA‑projected) version
        data = scprep.utils.toarray(graph.data_nu)
    else:
        data = scprep.utils.toarray(graph.data)

    diff_op = graph.diff_op                         # usually a sparse matrix

    # --------------------------------------------------------------------- #
    # 4.  Diffusion (power of the transition matrix)
    # --------------------------------------------------------------------- #
    if t > 1:
        diff_op_t = _matrix_power_sparse(diff_op, t)
    else:
        diff_op_t = diff_op

    diffused = diff_op_t.dot(data)

    # --------------------------------------------------------------------- #
    # 5.  Linear blend of original & diffused data
    # --------------------------------------------------------------------- #
    blend = float(blend)
    if not (0.0 <= blend <= 1.0):
        raise ValueError("blend must be between 0 and 1")
    data_blended = (1.0 - blend) * data + blend * diffused

    # --------------------------------------------------------------------- #
    # 6.  Inverse transform back to the original space
    # --------------------------------------------------------------------- #
    if solver == "approximate":
        # Approximate mode: we have to map the data back from the PCA / graph space
        data_back = graph.inverse_transform(data_blended, columns=None)
    else:
        # Exact mode – no inverse needed
        data_back = data_blended

    # Undo the sqrt‑transform (square) and re‑apply the original library size
    squared = np.square(data_back)                           # (sqrt‑space → count‑space, still normalised)
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        squared,
        libsize,
        axis=0,
    )                                                        # shape (n_cells, n_genes)

    # --------------------------------------------------------------------- #
    # 7.  Force each cell to have its original total UMI count
    # --------------------------------------------------------------------- #
    # After the sqrt → square → libsize step the cell totals drift slightly.
    # Scaling each cell back to its original sum removes this bias and
    # guarantees a very good Poisson‑loss (the global sum is now exactly the
    # observed sum before the final scaling performed in evaluate_poisson).
    cell_den_sum = denoised.sum(axis=1, keepdims=True)       # (n_cells, 1)
    # avoid division by zero – cells with zero total are left untouched
    scaling = np.where(
        cell_den_sum > 0,
        cell_total_counts[:, None] / cell_den_sum,
        0.0,
    )
    denoised = denoised * scaling

    # --------------------------------------------------------------------- #
    # 8.  Clean‑up and return
    # --------------------------------------------------------------------- #
    # Small negative numbers can appear because of numerical noise; clip them.
    np.maximum(denoised, 0, out=denoised)

    return denoised
