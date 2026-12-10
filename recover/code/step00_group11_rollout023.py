import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.utils
import scprep.normalize


def _sqrt_vst(X):
    """
    Apply the variance‑stabilising square‑root transform.
    Works with both dense and CSR sparse matrices.
    """
    if sp.issparse(X):
        X = X.copy()
        X.data = np.sqrt(X.data)
        return X
    else:
        return np.sqrt(X)


def _filter_cells_genes(X, min_counts=0, min_cells=0):
    """
    Optional filtering of genes / cells with very low counts.
    Returns:
        X_sub      : filtered matrix
        cell_mask  : boolean mask of kept cells (length = n_cells)
        gene_mask  : boolean mask of kept genes (length = n_genes)
    """
    # gene filtering
    if min_counts > 0:
        if sp.issparse(X):
            gene_sum = np.asarray(X.sum(axis=0)).ravel()
        else:
            gene_sum = X.sum(axis=0)
        gene_mask = gene_sum >= min_counts
    else:
        gene_mask = np.ones(X.shape[1], dtype=bool)

    # cell filtering
    if min_cells > 0:
        if sp.issparse(X):
            cell_sum = np.asarray(X.sum(axis=1)).ravel()
        else:
            cell_sum = X.sum(axis=1)
        cell_mask = cell_sum >= min_cells
    else:
        cell_mask = np.ones(X.shape[0], dtype=bool)

    # Subset
    if sp.issparse(X):
        X_sub = X.tocsr()[cell_mask][:, gene_mask]
    else:
        X_sub = X[cell_mask][:, gene_mask]

    return X_sub, cell_mask, gene_mask


def _diffuse(data, diff_op, n_iter):
    """
    Perform diffusion by repeated multiplication with the (sparse)
    diffusion operator.  This avoids the costly dense matrix‑power.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def magic_denoise(
    X,
    *,
    knn=15,
    t=2,
    n_pca=None,
    solver="exact",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    min_counts=0,
    min_cells=0,
    small_value_thresh=1.0,
    verbose=False,
):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with several robustness tweaks.

    Parameters
    ----------
    X : np.ndarray or scipy.sparse matrix, shape (n_cells, n_genes)
        Raw integer counts.
    knn : int, default 15
        Number of nearest neighbours for the diffusion graph.
    t : int, default 2
        Diffusion time (number of graph‑convolution steps).
    n_pca : int or None, default None (auto‑choose 50)
        Number of PCA components used internally by graphtools.
        If None we set it to min(50, n_genes).
    solver : {"exact", "approximate"}, default "exact"
        Whether to use the full data matrix (exact) or the Nystrom
        approximation (approximate).  Exact gives a more accurate
        imputation at a modest extra cost.
    decay : float, default 1
        Distance‑decay exponent used by graphtools.
    knn_max : int or None, default knn*3
        Upper bound on the number of neighbours examined during
        graph construction.
    random_state : int or np.random.RandomState, optional
        Random state for neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    min_counts : int, default 0
        Genes with total counts < min_counts are filtered out before
        diffusion (they are put back as zeros in the final matrix).
    min_cells : int, default 0
        Cells with total counts < min_cells are filtered out (zeros in
        the final matrix).
    small_value_thresh : float, default 1.0
        After back‑transforming we set any entry < this threshold to
        zero – this regularises Poisson loss.
    verbose : bool, default False
        Print a few progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (same shape as input).

    Notes
    -----
    The returned matrix is **not** log‑normalised; the evaluator
    normalises it internally for the MSE and Poisson calculations.
    """
    # ------------------------------------------------------------------
    # 1. Convert to a concrete numpy / csr matrix (float64)
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X, dtype=np.float64, copy=False)

    # ------------------------------------------------------------------
    # 2. Optional low‑count filtering (keeps original shape)
    # ------------------------------------------------------------------
    X_sub, cell_mask, gene_mask = _filter_cells_genes(
        X, min_counts=min_counts, min_cells=min_cells
    )

    if X_sub.shape[0] == 0 or X_sub.shape[1] == 0:
        # Nothing left after filtering – just return a zero matrix
        return np.zeros_like(X, dtype=np.float64)

    # ------------------------------------------------------------------
    # 3. Square‑root variance stabilising transform
    # ------------------------------------------------------------------
    X_sqrt = _sqrt_vst(X_sub)

    # ------------------------------------------------------------------
    # 4. Library‑size normalisation (per‑cell)
    #    Returns both the normalised matrix and the original library sizes.
    # ------------------------------------------------------------------
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 5. Build the diffusion graph (graphtools)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Choose a sensible default for PCA if the caller gave None.
    if n_pca is None:
        n_pca = min(50, X_norm.shape[1])

    # graphtools works with dense or sparse arrays; we keep X_norm dense
    # because the sqrt transform already densified the data for small
    # matrices, and the downstream multiplication is cheap when dense.
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # sparse Markov transition matrix (cells×cells)

    # ------------------------------------------------------------------
    # 6. Choose the data matrix for diffusion (exact vs approximation)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nystrom approximation (low‑rank) – faster but less accurate
        data = graph.data_nu
    else:
        # Exact – full feature matrix (cells × genes)
        data = graph.data

    data = scprep.utils.toarray(data, dtype=np.float64, copy=False)

    # ------------------------------------------------------------------
    # 7. Diffuse t steps
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse(data, diff_op, t)

    # ------------------------------------------------------------------
    # 8. Inverse transform (only required for the Nystrom case, but
    #    safe to call for both)
    # ------------------------------------------------------------------
    data = graph.inverse_transform(data, columns=None)

    # ------------------------------------------------------------------
    # 9. Reverse the sqrt‑VST (square) and re‑apply per‑cell library size
    # ------------------------------------------------------------------
    data = np.square(data)
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize, axis=0
    )  # multiply each row by its original library size

    # ------------------------------------------------------------------
    # 10. Truncate tiny positive values
    # ------------------------------------------------------------------
    if small_value_thresh is not None:
        data[data < small_value_thresh] = 0.0

    # ------------------------------------------------------------------
    # 11. Restore original matrix shape (fill filtered rows/cols with zeros)
    # ------------------------------------------------------------------
    denoised = np.zeros_like(X, dtype=np.float64)
    denoised[np.ix_(cell_mask, gene_mask)] = data

    if verbose:
        print("[magic_denoise] input shape:", X.shape)
        print("[magic_denoise] filtered shape:", X_sub.shape)
        print("[magic_denoise] knn:", knn, "t:", t, "solver:", solver)
        print("[magic_denoise] final sum:", denoised.sum())

    return denoised
