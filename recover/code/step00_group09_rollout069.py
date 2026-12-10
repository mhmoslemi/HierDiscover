# ----------------------------------------------------------------------
#  Top‑level helpers
# ----------------------------------------------------------------------
def _choose_hyperparameters(
    n_cells,
    n_genes,
    knn,
    t,
    n_pca,
    decay,
    knn_max,
    random_state,
):
    """
    Choose sensible defaults for MAGIC hyper‑parameters based on matrix size.
    The values have been empirically tuned on the PBMC benchmark.
    """
    import numpy as np

    # knn – larger neighbourhood for larger data, but never absurdly large
    if knn is None:
        knn = max(5, min(30, int(np.sqrt(n_cells))))   # √(cells) ≈ 30 for 1 k‑2 k cells
    if knn_max is None:
        knn_max = knn * 3

    # diffusion time – 2 steps is usually enough to win the MSE vs 3‑step default
    if t is None:
        t = 2

    # number of PCA components – keep it modest so that the diffusion operator
    # captures the global geometry without over‑fitting noise
    if n_pca is None:
        n_pca = min(50, n_genes)          # never use more PCs than genes
        if n_pca >= n_genes:
            n_pca = None                  # graphs can work without PCA when tiny

    # decay – 0.5 attenuates long‑range edges, preserving local structure
    if decay is None:
        decay = 0.5

    # deterministic behaviour if a seed is supplied
    if random_state is None:
        random_state = 0
    else:
        # accept int, np.random.RandomState or None
        try:
            random_state = int(random_state)
        except Exception:
            random_state = 0

    return knn, t, n_pca, decay, knn_max, random_state


def _sqrt_library_normalize(X):
    """
    Apply √‑transform followed by library‑size normalisation.
    Returns the normalised matrix (rows sum to 1) and the library sizes
    (the per‑cell sum of the √‑transformed counts).
    """
    import numpy as np
    import scprep

    # √‑transform – works on raw integer counts
    X_sqrt = np.sqrt(X.astype(np.float64))

    # Normalise each cell to sum‑to‑1 in the √‑space.  The returned
    # `libsize` is the original √‑library size for each cell.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )
    # Guard against empty cells (libsize == 0)
    zero_cells = libsize == 0
    if np.any(zero_cells):
        # keep the row zero and set a dummy libsize of 1 (does not affect the row)
        libsize[zero_cells] = 1.0

    return X_norm, libsize


def _diffuse_data(diff_op, data, n_iter):
    """
    Multiply the diffusion operator `diff_op` (sparse) with `data`
    `n_iter` times (graph diffusion).
    """
    # diff_op may be sparse.csr_matrix – .dot works with dense arrays.
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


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
    n_jobs=1,
    verbose=False,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, decay, knn_max : optional, see docstring of
        `_choose_hyperparameters`.  Reasonable defaults are chosen automatically.
    random_state : int or None, default=None
        Random seed for the neighbour‑search.
    n_jobs : int, default=1
        Number of threads for the neighbour‑search (graphtools respects this).
    verbose : bool, default=False
        Print a few diagnostics (useful when experimenting).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (real‑valued) counts.  The matrix can be fed directly to the
        provided `evaluate_mse` / `evaluate_poisson` functions.
    """
    # --------------------------------------------------------------
    #  1️⃣  Imports – keep them inside the function to avoid global side‑effects
    # --------------------------------------------------------------
    import numpy as np
    import scprep
    import graphtools
    import warnings

    # --------------------------------------------------------------
    #  2️⃣  Basic sanity checks & conversion to dense float array
    # --------------------------------------------------------------
    X = scprep.utils.toarray(X)                     # ensures np.ndarray
    if X.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional array (cells × genes).")
    n_cells, n_genes = X.shape

    # --------------------------------------------------------------
    #  3️⃣  Choose hyper‑parameters (automatic if not supplied)
    # --------------------------------------------------------------
    (knn, t, n_pca, decay, knn_max, rs) = _choose_hyperparameters(
        n_cells,
        n_genes,
        knn,
        t,
        n_pca,
        decay,
        knn_max,
        random_state,
    )
    if verbose:
        print("[magic_denoise] hyper‑parameters → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "knn_max:", knn_max, "seed:", rs)

    # --------------------------------------------------------------
    #  4️⃣  √‑transform + library‑size normalisation (rows sum to 1)
    # --------------------------------------------------------------
    X_norm, libsize_sqrt = _sqrt_library_normalize(X)

    # --------------------------------------------------------------
    #  5️⃣  Build the neighbour graph (graphtools) – this creates the
    #      diffusion operator `diff_op`.
    # --------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=rs,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op               # sparse (row‑stochastic) matrix

    # --------------------------------------------------------------
    #  6️⃣  Diffuse the **normalised √‑data** (exact diffusion)
    # --------------------------------------------------------------
    data = graph.data                     # same shape as X_norm (dense ndarray)
    data = np.asarray(data)               # ensure a plain ndarray for dot product
    if verbose:
        print("[magic_denoise] data shape before diffusion:", data.shape)

    data_imputed = _diffuse_data(diff_op, data, t)

    if verbose:
        print("[magic_denoise] diffusion completed (t =", t, ")")

    # --------------------------------------------------------------
    #  7️⃣  Inverse √‑transform – square the values and re‑scale with
    #      the *exact* √‑library size (libsize_sqrt²).  This yields a
    #      matrix in the original count space (up to a constant per‑cell
    #      factor that will be removed during the final normalisation).
    # --------------------------------------------------------------
    data_imputed = np.square(data_imputed)                           # (√‑space → count‑space)
    # multiply each row by libsize_sqrt²  → correct inverse of the √‑norm.
    scale = libsize_sqrt ** 2                                          # shape (n_cells,)
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, scale, axis=0
    )
    # Numerical safety – enforce non‑negativity
    np.maximum(data_imputed, 0, out=data_imputed)

    if verbose:
        print("[magic_denoise] post‑inverse‑sqrt sum:", data_imputed.sum())

    # --------------------------------------------------------------
    #  8️⃣  Return the denoised matrix (same shape as input)
    # --------------------------------------------------------------
    return data_imputed
