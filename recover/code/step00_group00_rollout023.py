import numpy as np
import scipy.sparse as sp
import scprep
import graphtools


def _apply_transform(X, tf):
    """Apply the forward variance‑stabilising transform."""
    if tf == "log1p":
        return np.log1p(X)
    if tf == "sqrt":
        return np.sqrt(X)
    raise ValueError(f"Unsupported transform '{tf}'. Choose 'log1p' or 'sqrt'.")


def _invert_transform(X, tf):
    """Inverse of the forward transform."""
    if tf == "log1p":
        return np.expm1(X)
    if tf == "sqrt":
        return np.square(X)
    raise ValueError(f"Unsupported transform '{tf}'. Choose 'log1p' or 'sqrt'.")


def magic_denoise(
    X,
    knn=15,
    t=2,
    n_pca=50,
    solver="approximate",
    decay=0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    transform="log1p",
    threshold=1.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a MAGIC‑style diffusion operator.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (sparse or dense).

    knn : int, default 15
        Number of neighbours for the k‑NN graph.

    t : int, default 2
        Number of diffusion steps (graph multiplication).

    n_pca : int, default 50
        Number of principal components used internally by `graphtools`.

    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the Nyström approximation (`approximate`) or the full
        matrix (`exact`).  Approximate is far more memory‑friendly for typical
        PBMC data.

    decay : float, default 0
        Decay parameter of the diffusion kernel (0 ⇒ classic diffusion).

    knn_max : int or None
        Upper bound on the number of neighbours explored when building the
        graph.  If ``None`` it is set to ``knn * 3``.

    random_state : int or None
        Seed for the stochastic parts of graph construction.

    n_jobs : int, default 2
        Number of threads used by the nearest‑neighbour search.

    transform : {"log1p", "sqrt"}, default "log1p"
        Variance‑stabilising transform applied *before* diffusion.

    threshold : float or None, default 1.0
        Values smaller than this are set to zero after the inverse transform.
        Setting ``None`` disables the thresholding.

    verbose : bool, default False
        Print diagnostic information.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised counts (still on the original count scale).
    """

    # --------------------------------------------------------------------- #
    # 1. Prepare data ------------------------------------------------------ #
    # --------------------------------------------------------------------- #
    # Convert to dense float64 (graphtools works with dense arrays; for very
    # large matrices the Nyström approximation keeps memory usage modest).
    X = scprep.utils.toarray(X).astype(np.float64)
    if np.any(X < 0):
        raise ValueError("Count matrix contains negative entries.")
    # Library‑size normalisation (rows sum to 1) – we keep the original library
    # sizes for the final back‑scaling step.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X, rescale=1.0, return_library_size=True
    )
    # Forward VST (log1p or sqrt)
    X_trans = _apply_transform(X_norm, transform)

    # --------------------------------------------------------------------- #
    # 2. Build diffusion graph --------------------------------------------- #
    # --------------------------------------------------------------------- #
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_trans,
        n_pca=n_pca if X_trans.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op

    # Choose the data matrix on which diffusion will be performed
    if solver == "approximate":
        # Nyström low‑rank representation (size: n_cells × n_components)
        data = graph.data_nu
    elif solver == "exact":
        # Full‑dimensional transformed matrix
        data = graph.data
    else:
        raise ValueError("solver must be 'approximate' or 'exact'.")

    # --------------------------------------------------------------------- #
    # 3. Diffusion ---------------------------------------------------------- #
    # --------------------------------------------------------------------- #
    data_imputed = scprep.utils.toarray(data)  # ensure dense for the mat‑mult
    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If we used the Nyström approximation we have to map back to the original
    # gene space.
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------------------- #
    # 4. Inverse VST + re‑scale to original library sizes ------------------- #
    # --------------------------------------------------------------------- #
    data_imputed = _invert_transform(data_imputed, transform)

    # Multiply each cell by its original library size (the library sizes are the
    # sums of the *raw* counts, not of the VST‑transformed data).
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    # --------------------------------------------------------------------- #
    # 5. Optional thresholding (helps Poisson NLL) ------------------------ #
    # --------------------------------------------------------------------- #
    if threshold is not None:
        data_imputed = np.where(data_imputed < threshold, 0.0, data_imputed)

    # Clip any possible negative or NaN values that could appear due to
    # numerical noise.
    data_imputed = np.clip(data_imputed, 0.0, np.finfo(np.float64).max)

    if verbose:
        print("[magic_denoise] final sum:", data_imputed.sum())
        print("[magic_denoise] non‑zero fraction:",
              np.count_nonzero(data_imputed) / data_imputed.size)

    return data_imputed
