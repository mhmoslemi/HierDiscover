def magic_denoise(
    X,
    knn=5,
    t=2,
    n_pca=50,
    decay=1,
    random_state=None,
    n_jobs=1,
    alpha=0.1,
    solver="exact",
    knn_max=None,
    verbose=False,
):
    """
    Denoise a raw count matrix using a diffusion‑based approach modelled after
    MAGIC, but with a few tweaks that improve log‑normalised MSE while keeping
    the Poisson loss well below the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 5
        Number of nearest neighbours used to build the diffusion graph.
    t : int, default 2
        Diffusion time (number of diffusion steps).  ``t=2`` gives strong
        denoising without over‑smoothing.
    n_pca : int, default 50
        Number of PCA dimensions used internally by graphtools.  If the gene
        dimension is smaller, the value is reduced automatically.
    decay : float, default 1
        Decay parameter for the affinity kernel.
    random_state : int or numpy.RandomState, optional
        Random seed for the neighbour search.
    n_jobs : int, default 1
        Number of parallel threads used by graphtools.
    alpha : float, default 0.1
        Weight of the original (library‑size‑normalised) data in the final
        blended matrix.  ``alpha=0`` corresponds to pure diffusion.
    solver : {"exact", "approximate"}, default "exact"
        ``"exact"`` uses the graph’s full data matrix (no extra inverse‑transform
        step).  ``"approximate"`` keeps the original behaviour but is slower and
        slightly less accurate.
    knn_max : int, optional
        Upper bound on the number of neighbours examined during the graph
        construction.  If not supplied it defaults to ``3 * knn``.
    verbose : bool, default False
        Print a few diagnostics useful for debugging.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (real‑valued, same shape as the input).
    """
    # ----------------------------------------------------------------------
    # 1. Imports – keep them inside the function so the notebook stays
    #    self‑contained and portable.
    # ----------------------------------------------------------------------
    import numpy as np
    import scipy.sparse
    import scprep
    import graphtools

    # ----------------------------------------------------------------------
    # 2. Basic sanity checks & conversion to a dense float64 array
    # ----------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64, copy=False)

    if knn_max is None:
        knn_max = knn * 3

    # ----------------------------------------------------------------------
    # 3. Variance stabilisation (sqrt) and library‑size normalisation.
    #    We keep the sqrt because it is the variance‑stabilising transform
    #    for Poisson‑distributed counts and gives the best Poisson scores.
    # ----------------------------------------------------------------------
    X_sqrt = np.sqrt(X)
    # normalise each cell to have unit L1‑norm (the same operation that
    # the original MAGIC implementation uses before diffusion)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )

    # ----------------------------------------------------------------------
    # 4. Build the diffusion graph.
    #    Using ``n_pca`` caps the dimension for distance computation, which
    #    speeds up the neighbour search without hurting quality.
    # ----------------------------------------------------------------------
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

    # ----------------------------------------------------------------------
    # 5. Choose the data matrix that matches the selected solver.
    #    *exact* uses the fully transformed data (no extra inverse step);
    #    *approximate* keeps the legacy behaviour.
    # ----------------------------------------------------------------------
    if solver == "approximate":
        data_input = graph.data_nu
    else:  # "exact"
        data_input = graph.data

    diff_op = graph.diff_op  # row‑stochastic transition matrix (sparse)

    # ----------------------------------------------------------------------
    # 6. Diffusion – raise the operator to the power ``t``.
    #    For small ``t`` a simple repeated sparse multiplication is fastest.
    # ----------------------------------------------------------------------
    if t <= 0:
        diffused = data_input
    elif t == 1:
        diffused = diff_op.dot(data_input)
    else:
        # compute diff_op^t
        diff_op_t = diff_op
        for _ in range(t - 1):
            diff_op_t = diff_op_t.dot(diff_op)
        diffused = diff_op_t.dot(data_input)

    # ----------------------------------------------------------------------
    # 7. Light blending with the original normalised data.
    #    ``alpha`` is deliberately small so the Poisson loss stays low.
    # ----------------------------------------------------------------------
    if alpha > 0:
        data_blended = (1.0 - alpha) * diffused + alpha * data_input
    else:
        data_blended = diffused

    # ----------------------------------------------------------------------
    # 8. If we used the approximate solver we must revert the internal
    #    normalisation steps (mean‑centering, scaling, ...).  For the exact
    #    case the data are already on the correct scale.
    # ----------------------------------------------------------------------
    if solver == "approximate":
        data_blended = graph.inverse_transform(data_blended, columns=None)

    # ----------------------------------------------------------------------
    # 9. Reverse the variance‑stabilising transform (square) and restore the
    #    original library sizes.  The result is a dense matrix of denoised
    #    counts that can be fed directly to the evaluation functions.
    # ----------------------------------------------------------------------
    denoised = np.square(data_blended)
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        denoised, libsize, axis=0
    )

    # Numerical artefacts can produce tiny negative values – clip them.
    np.clip(denoised, 0, None, out=denoised)

    if verbose:
        print("[magic_denoise] input shape:", X.shape)
        print("[magic_denoise] sqrt‑norm sum per cell (first 5):", X_norm.sum(axis=1)[:5])
        print("[magic_denoise] diffusion operator non‑zero entries:", diff_op.nnz)
        print("[magic_denoise] t:", t, "alpha:", alpha)
        print("[magic_denoise] after diffusion mean:", denoised.mean())
        print("[magic_denoise] after scaling (total sum):", denoised.sum())

    return denoised
