def magic_denoise(
    X,
    knn=15,
    t=3,
    n_pca=50,
    solver="approximate",
    decay=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    raw_keep_thresh=3,
    zero_thresh=0.1,
    verbose=False,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 15
        Number of nearest neighbours for the affinity graph.
    t : int, default 3
        Number of diffusion steps (graph operator is raised to this power).
    n_pca : int, default 50
        Number of principal components used internally for neighbour search.
    solver : {'approximate', 'exact'}, default 'approximate'
        Whether to use the Nystroem approximation (fast) or the exact operator.
    decay : float, default 0.5
        Exponential decay for the kernel (smaller = tighter neighbourhood).
    knn_max : int or None, optional
        Upper bound on neighbours searched; if None defaults to ``knn*3``.
    random_state : int or None, optional
        Seed for reproducible neighbour search.
    n_jobs : int, default 2
        Number of CPU cores graphtools may use.
    raw_keep_thresh : float, default 3
        Raw count threshold – entries ≥ this value are copied from the original
        matrix after diffusion (preserves strong signals).
    zero_thresh : float, default 0.1
        After diffusion any value smaller than this is set to zero (reduces
        false‑positive low‑level predictions and improves Poisson loss).
    verbose : bool, default False
        Print a brief status line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (real‑valued) count matrix.
    """
    import numpy as np
    import scprep
    import scprep.utils
    import scprep.normalize
    import graphtools

    # --------------------------------------------------------------
    # 1.  Raw data – force dense float64 for downstream arithmetic
    # --------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)

    # --------------------------------------------------------------
    # 2.  Variance‑stabilising transform (Freeman–Tukey)
    # --------------------------------------------------------------
    # sqrt(count + 0.5) works well for Poisson‑like data and keeps zeros
    X_vst = np.sqrt(X_raw + 0.5)

    # --------------------------------------------------------------
    # 3.  Library‑size normalisation (rows sum to 1)
    # --------------------------------------------------------------
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1, return_library_size=True
    )
    # libsize has shape (n_cells,) – the original √‑library size for each cell

    # --------------------------------------------------------------
    # 4.  Build the affinity graph
    # --------------------------------------------------------------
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
        verbose=0,
    )

    # --------------------------------------------------------------
    # 5.  Choose the matrix that will be diffused
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu            # the normalised data actually used by the Nystroem approx.
    else:
        data = scprep.utils.toarray(graph.data)

    # --------------------------------------------------------------
    # 6.  Diffusion: (diff_op ** t) @ data
    # --------------------------------------------------------------
    # diff_op is a (cells × cells) stochastic matrix (usually sparse)
    diff_op = graph.diff_op
    diff_dense = scprep.utils.toarray(diff_op)          # dense version – cheap for typical PBMC sizes
    diff_dense_t = np.linalg.matrix_power(diff_dense, t)   # (cells, cells)

    # Apply the diffusion operator once (instead of t repeated multiplications)
    data_imputed = diff_dense_t.dot(data)

    # --------------------------------------------------------------
    # 7.  Inverse transform (only needed for the approximate solver)
    # --------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------------
    # 8.  Undo the VST and rescale to the original library size
    # --------------------------------------------------------------
    # square → undo sqrt, multiply by the original √‑library size,
    # then subtract the +0.5 offset that we added before the VST.
    data_imputed = np.square(data_imputed)
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )
    # subtract the 0.5 offset and force non‑negativity
    np.subtract(data_imputed, 0.5, out=data_imputed)
    np.maximum(data_imputed, 0, out=data_imputed)

    # --------------------------------------------------------------
    # 9.  Post‑processing – tiny values to zero (helps Poisson loss)
    # --------------------------------------------------------------
    if zero_thresh is not None and zero_thresh > 0:
        tiny = data_imputed < zero_thresh
        data_imputed[tiny] = 0.0

    # --------------------------------------------------------------
    # 10. Preserve clearly expressed genes (helps MSE)
    # --------------------------------------------------------------
    if raw_keep_thresh is not None and raw_keep_thresh > 0:
        high_expr = X_raw >= raw_keep_thresh
        data_imputed[high_expr] = X_raw[high_expr]

    if verbose:
        print("[magic_denoise] final sum = {:.6f}, non‑zero = {}".format(
            data_imputed.sum(), np.count_nonzero(data_imputed)
        ))

    return data_imputed
