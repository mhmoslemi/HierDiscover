def magic_denoise(X, **kwargs):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with a few practical tweaks that improve log‑space MSE while
    respecting the Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (can be sparse or dense).

    Keyword arguments (all optional)
    --------------------------------
    knn : int, default 15
        Number of nearest neighbours used to build the diffusion
        graph.
    t : int, default 2
        Diffusion time (number of successive applications of the
        diffusion operator).
    n_pca : int or None, default 100
        Dimensionality of the PCA used internally by graphtools.
        If ``None`` the full dimensionality is used.
    solver : {"exact", "approximate"}, default "exact"
        Whether to use the exact diffusion operator (more accurate)
        or the Nystrom‑approximate version (faster on huge data).
    decay : float, default 1
        Decay parameter for the diffusion kernel.
    knn_max : int or None, default ``knn*3``
        Upper bound for the number of neighbours considered when
        constructing the graph.
    random_state : int or None, default None
        Random seed for reproducibility of the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    verbose : bool, default False
        Print progress information.
    threshold : float or None, default 0.5
        Values below this (in the final count space) are set to zero.
        ``None`` disables thresholding.

    Returns
    -------
    denoised_X : numpy.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) matrix, same shape as the input.
        The matrix is still in raw‑count space – the evaluation
        functions will normalise it internally.
    """
    # ------------------------------------------------------------------
    # 1. Parse kwargs and set defaults
    # ------------------------------------------------------------------
    knn = kwargs.get("knn", 15)
    t = kwargs.get("t", 2)
    n_pca = kwargs.get("n_pca", 100)
    solver = kwargs.get("solver", "exact")
    decay = kwargs.get("decay", 1)
    knn_max = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 2)
    verbose = kwargs.get("verbose", False)
    threshold = kwargs.get("threshold", 0.5)

    # ------------------------------------------------------------------
    # 2. Convert input to a dense float64 array (required by graphtools)
    # ------------------------------------------------------------------
    import numpy as np
    import graphtools
    import scprep
    import warnings

    # Preserve the original shape for safety
    X = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 3. Variance‑stabilising sqrt transform + library normalisation
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X)                         # sqrt is a standard VST for Poisson
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )                                            # rows now sum to 1, libsize = original totals

    # ------------------------------------------------------------------
    # 4. Build the diffusion graph
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # ``n_pca`` may be larger than the number of genes – protect against that
    if n_pca is not None and X_norm.shape[1] <= n_pca:
        n_pca = None

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op

    # ------------------------------------------------------------------
    # 5. Choose the data matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        # data_nu is the transformed data used in the Nyström approx.
        data_to_diffuse = graph.data_nu
    else:
        # exact mode – use the (already normalised) data matrix.
        data_to_diffuse = scprep.utils.to_array_or_spmatrix(graph.data)

    # Convert to dense numpy array for the matrix multiplications
    data_imputed = scprep.utils.toarray(data_to_diffuse)

    # ------------------------------------------------------------------
    # 6. Diffusion (t steps)
    # ------------------------------------------------------------------
    if t > 0:
        for step in range(t):
            data_imputed = diff_op.dot(data_imputed)
            if verbose:
                print(
                    f"[magic_denoise] diffusion step {step + 1}/{t}, "
                    f"global sum = {data_imputed.sum():.6f}"
                )

    # ------------------------------------------------------------------
    # 7. Inverse transformation (only needed for the approximate solver)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 8. Undo the sqrt VST (square) and enforce the original library size
    # ------------------------------------------------------------------
    data_imputed = np.square(data_imputed)

    # Rescale each cell to its original library size.
    # ``libsize`` is a 1‑d array of length n_cells.
    row_sums = data_imputed.sum(axis=1, keepdims=True)          # shape (n_cells, 1)
    # Avoid division by zero – rows with sum==0 stay zero after scaling.
    scale_factors = np.divide(
        libsize[:, None],
        row_sums,
        out=np.ones_like(row_sums),
        where=row_sums != 0,
    )
    data_imputed = data_imputed * scale_factors

    # ------------------------------------------------------------------
    # 9. Optional small‑value thresholding (helps MSE)
    # ------------------------------------------------------------------
    if threshold is not None:
        # Zero‑out entries that are very unlikely to be genuine signal.
        small_mask = data_imputed < threshold
        if np.any(small_mask):
            data_imputed[small_mask] = 0.0
            # After zeroing we have to re‑normalise the rows again.
            row_sums = data_imputed.sum(axis=1, keepdims=True)
            scale_factors = np.divide(
                libsize[:, None],
                row_sums,
                out=np.ones_like(row_sums),
                where=row_sums != 0,
            )
            data_imputed = data_imputed * scale_factors

    # ------------------------------------------------------------------
    # 10. Final safety – enforce non‑negativity and return
    # ------------------------------------------------------------------
    np.clip(data_imputed, 0, None, out=data_imputed)

    return data_imputed
