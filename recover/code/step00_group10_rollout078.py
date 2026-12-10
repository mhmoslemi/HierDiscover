import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import warnings


def _select_highly_variable_genes(X, n_hvg):
    """
    Simple variance‑based HVG selection.
    Returns the column indices of the top `n_hvg` genes.
    """
    if n_hvg is None or n_hvg >= X.shape[1]:
        return np.arange(X.shape[1])
    # variance across cells (float64, safe for dense or sparse)
    if sp.issparse(X):
        # variance for sparse matrix: E[x^2] - (E[x])^2
        # compute mean and mean of squares column‑wise
        col_sum = np.squeeze(np.asarray(X.sum(axis=0)))
        col_sq_sum = np.squeeze(np.asarray(X.multiply(X).sum(axis=0)))
        n = X.shape[0]
        mean = col_sum / n
        mean_sq = col_sq_sum / n
        var = mean_sq - mean ** 2
    else:
        var = np.var(X, axis=0)
    # pick the largest variances (argpartition is O(n))
    idx = np.argpartition(var, -n_hvg)[-n_hvg:]
    # sort selected indices for reproducibility
    idx = idx[np.argsort(var[idx])[::-1]]
    return idx


def _diffuse_matrix(diff_op, X, n_steps):
    """
    Apply the diffusion operator `diff_op` to matrix `X` `n_steps` times.
    `diff_op` is expected to be a row‑stochastic sparse matrix
    (as produced by graphtools.Graph).
    """
    if n_steps <= 0:
        return X
    # Use the sparse @ dense multiplication – fast for typical knn graphs
    X_out = X
    for _ in range(n_steps):
        if sp.issparse(diff_op):
            X_out = diff_op.dot(X_out)
        else:
            X_out = diff_op @ X_out
    return X_out


def magic_denoise(
    X,
    *,
    knn=10,
    t=2,
    n_pca=30,
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    verbose=False,
    n_hvg=2000,
    # backward‑compatibility placeholders – ignored in this implementation
    solver=None,
    **_unused_kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑like diffusion
    on √‑transformed counts (no library‑size normalisation before diffusion).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn : int, default 10
        Number of neighbours for the k‑NN graph.
    t : int, default 2
        Number of diffusion steps (power of the diffusion operator).
    n_pca : int or None, default 30
        Dimensionality reduction before neighbour search.
        If ``None`` the full feature space is used.
    decay : float, default 1
        Decay parameter for the Gaussian kernel (graphtools).
    knn_max : int or None, default ``knn * 3``
        Maximum number of neighbours considered when building the
        approximate k‑NN graph.
    random_state : int or None
        Seed for the randomised parts of graph construction.
    n_jobs : int, default 1
        Number of threads used by graphtools.
    verbose : bool, default False
        Print progress information.
    n_hvg : int or None, default 2000
        Number of highly‑variable genes used **only for graph construction**.
        The full gene set is still denoised.
    solver, **_unused_kwargs
        Accepted for API compatibility – ignored.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) expression matrix.  Values are non‑negative.
    """
    # ------------------------------------------------------------------
    # 0. Basic sanity checks & conversion
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] converting input to dense float64 …")
    X = scprep.utils.toarray(X).astype(np.float64)

    n_cells, n_genes = X.shape
    if knn >= n_cells:
        warnings.warn("knn >= n_cells – reducing to n_cells-1")
        knn = max(1, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 1. Variance‑stabilising square‑root transform (no offset)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] applying sqrt‑transform …")
    X_sqrt = np.sqrt(X)

    # ------------------------------------------------------------------
    # 2. Choose genes for graph construction (highly variable)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] selecting HVGs (n_hvg = %s) …" % n_hvg)
    hvg_idx = _select_highly_variable_genes(X_sqrt, n_hvg)
    X_graph = X_sqrt[:, hvg_idx]

    # ------------------------------------------------------------------
    # 3. Build the diffusion graph (using graphtools)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] building graphtools.Graph …")
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if (n_pca is not None and X_graph.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic sparse matrix

    # ------------------------------------------------------------------
    # 4. Diffuse the full √‑matrix (not just the HVGs)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] diffusing (t = %d) …" % t)
    X_diffused = _diffuse_matrix(diff_op, X_sqrt, t)

    # ------------------------------------------------------------------
    # 5. Inverse the sqrt transform (square) and enforce non‑negativity
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] inverting sqrt‑transform …")
    X_denoised = np.square(X_diffused)
    # Numerical errors may produce tiny negatives – clip them
    X_denoised = np.maximum(X_denoised, 0.0)

    # ------------------------------------------------------------------
    # 6. (Optional) add a tiny epsilon to avoid exact zeros in Poisson NLL
    # ------------------------------------------------------------------
    eps = 1e-12
    X_denoised += eps

    if verbose:
        print("[magic_denoise] finished – shape:", X_denoised.shape)

    return X_denoised
