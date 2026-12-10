def magic_denoise(
    X,
    knn=30,
    t=2,
    n_pca=50,
    solver="approximate",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    verbose=False,
    transform="log1p",
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    in a variance‑stabilising transformed space.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, optional (default=30)
        Number of nearest neighbours for the graph.
    t : int, optional (default=2)
        Number of diffusion steps (graph multiplication).
    n_pca : int, optional (default=50)
        Dimensionality of the internal PCA used by graphtools.
    solver : {'approximate', 'exact'}, optional (default='approximate')
        Whether to use the low‑dimensional Nyström approximation (fast) or
        the exact diffusion matrix.
    decay : float, optional (default=1)
        Width of the Gaussian kernel for the graph.
    knn_max : int or None, optional
        Upper bound on the number of neighbours examined when building the
        graph.  If ``None`` it is set to ``3 * knn``.
    random_state : int or None, optional
        Seed for the stochastic parts of the graph construction.
    n_jobs : int, optional (default=2)
        Number of CPU cores used by graphtools.
    verbose : bool, optional (default=False)
        Print some progress information.
    transform : {'sqrt', 'log1p'}, optional (default='log1p')
        Transform applied after library‑size normalisation.  ``'sqrt'`` reproduces
        the classic MAGIC pipeline; ``'log1p'`` is the VST that aligns with the
        downstream log‑normalised MSE evaluation.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float, non‑negative).  The matrix is on the
        original count scale (i.e. it can be directly fed to the provided
        evaluation functions).
    """
    # ----------------------------------------------------------------------
    #  Imports – kept inside the function to avoid global side effects.
    # ----------------------------------------------------------------------
    import numpy as np
    import scprep
    import graphtools

    # ----------------------------------------------------------------------
    #  1️⃣  Convert to a dense float array
    # ----------------------------------------------------------------------
    X_dense = scprep.utils.toarray(X).astype(np.float64)

    # ----------------------------------------------------------------------
    #  2️⃣  Library‑size normalisation (reverse‑normalisation strategy)
    # ----------------------------------------------------------------------
    #   After this step each cell sums to 1.0 (i.e. proportions).
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_dense, rescale=1.0, return_library_size=True
    )

    # ----------------------------------------------------------------------
    #  3️⃣  Variance‑stabilising transform
    # ----------------------------------------------------------------------
    if transform == "sqrt":
        X_trans = np.sqrt(X_norm)
    elif transform == "log1p":
        X_trans = np.log1p(X_norm)   # log(1 + proportion)
    else:
        raise ValueError(f"Unsupported transform '{transform}'. Use 'sqrt' or 'log1p'.")

    # ----------------------------------------------------------------------
    #  4️⃣  Build the k‑NN graph
    # ----------------------------------------------------------------------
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
    diff_op = graph.diff_op  # Markov transition matrix (rows sum to 1)

    # ----------------------------------------------------------------------
    #  5️⃣  Grab the data matrix used for diffusion
    # ----------------------------------------------------------------------
    if solver == "approximate":
        # Nyström‑approximation (fast)
        data_mat = graph.data_nu
    else:
        # Exact data matrix (slower but a bit more accurate)
        data_mat = graph.data

    # Ensure we work with a dense NumPy array for the subsequent multiplications
    data_imputed = scprep.utils.toarray(data_mat)

    # ----------------------------------------------------------------------
    #  6️⃣  Diffusion (t matrix multiplications)
    # ----------------------------------------------------------------------
    #   We deliberately use the iterative route (diff_op.dot) because it works
    #   for both dense and sparse diff_op and avoids constructing a dense
    #   power matrix.
    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # ----------------------------------------------------------------------
    #  7️⃣  If we used the Nyström approximation, map back to the full space
    # ----------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ----------------------------------------------------------------------
    #  8️⃣  Inverse of the variance‑stabilising transform
    # ----------------------------------------------------------------------
    if transform == "sqrt":
        X_back = np.square(data_imputed)
    else:  # log1p
        X_back = np.expm1(data_imputed)

    # Numerical noise can produce tiny negative values; clip them.
    np.maximum(X_back, 0, out=X_back)

    # ----------------------------------------------------------------------
    #  9️⃣  Rescale to the original library sizes (undo the reverse normalisation)
    # ----------------------------------------------------------------------
    denoised = X_back * libsize[:, None]   # broadcast libsize (n_cells,)

    if verbose:
        print("[magic_denoise] finished")
        print(f"    input shape      : {X_dense.shape}")
        print(f"    final sum        : {denoised.sum():.6f}")
        print(f"    non‑zero atoms   : {np.count_nonzero(denoised)} / {denoised.size}")

    return denoised
