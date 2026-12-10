def magic_denoise(
    X,
    knn: int = 20,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    alpha: float = 0.6,
    verbose: bool = False,
):
    """
    MAGIC‑style denoising with a weighted mixture of original and diffused
    representations.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI count matrix.
    knn : int, default 20
        Number of neighbours for the k‑NN graph.
    t : int, default 3
        Diffusion time (power of the diffusion operator).
    n_pca : int, default 50
        Number of principal components used by ``graphtools`` to build the
        affinity matrix (set to ``None`` to disable PCA).
    solver : {{'approximate', 'exact'}}, default 'approximate'
        Whether to use the fast approximate diffusion operator (the usual
        MAGIC setting) or the exact one.
    decay : float, default 1.0
        Exponential decay used by ``graphtools.Graph``.
    knn_max : int or None, default ``knn*3``
        Upper bound for the neighbour search.
    random_state : int or None, default None
        Random seed for reproducibility (used by ``graphtools``).
    n_jobs : int, default 1
        Number of CPU cores for the graph construction.
    alpha : float in [0, 1], default 0.6
        Weight of the diffused signal in the final mixture:
        ``output = (1‑α) * original + α * diffused``.
        ``α=1`` reproduces the classic MAGIC output.
    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still on the original count scale; the
        evaluation code will re‑normalise it as required).
    """
    # ------------------------------------------------------------------
    # Imports – done inside the function to keep the global namespace clean
    # ------------------------------------------------------------------
    import numpy as np
    import graphtools
    import scprep
    import warnings

    # ------------------------------------------------------------------
    # Basic sanity checks
    # ------------------------------------------------------------------
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("`alpha` must lie in the interval [0, 1].")
    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 1) Square‑root variance stabilisation
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2) Library‑size normalisation (after sqrt)
    # ------------------------------------------------------------------
    # ``rescale=1`` forces each cell to sum to 1 after the normalisation.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # ``libsize`` has shape (n_cells,) – reshape for later broadcasting
    libsize = libsize.reshape(-1, 1)

    # ------------------------------------------------------------------
    # 3) Build the diffusion graph on the normalised √‑data
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Building diffusion graph …")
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

    # ------------------------------------------------------------------
    # 4) Choose the matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Normalised data that will be transformed back later
        data_for_diffusion = graph.data_nu
    else:
        data_for_diffusion = graph.data

    # Keep a copy of the *original* normalised representation (before diffusion)
    data_original = scprep.utils.toarray(data_for_diffusion)

    # ------------------------------------------------------------------
    # 5) Diffusion (power of the diffusion operator)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op
    diff_op_dense = scprep.utils.toarray(diff_op)

    if t > 0 and diff_op_dense.shape[1] < data_original.shape[1]:
        # Small enough that we can afford the dense matrix power
        if verbose:
            print("[magic_denoise] Using dense matrix power for diffusion …")
        diff_op_t = np.linalg.matrix_power(diff_op_dense, t)
        data_diffused = diff_op_t.dot(data_original)
    else:
        if verbose:
            print("[magic_denoise] Iterative diffusion (t = {}) …".format(t))
        data_diffused = data_original.copy()
        for _ in range(t):
            data_diffused = diff_op_dense.dot(data_diffused)

    # ------------------------------------------------------------------
    # 6) Mix original and diffused signal (the key improvement)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Mixing original & diffused matrices (α = {:.2f})".format(alpha))
    data_mixed = (1.0 - alpha) * data_original + alpha * data_diffused

    # ------------------------------------------------------------------
    # 7) Inverse‑transform back to the √‑space (only needed for the
    #    approximate solver)
    # ------------------------------------------------------------------
    if solver == "approximate":
        if verbose:
            print("[magic_denoise] Inverse‑transform to original √‑scale …")
        data_mixed = graph.inverse_transform(data_mixed, columns=None)

    # Ensure we are working with a dense ``np.ndarray`` from here on
    data_mixed = scprep.utils.toarray(data_mixed)

    # ------------------------------------------------------------------
    # 8) Undo the square‑root transformation and re‑apply the original
    #    library‑size factor.
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Re‑squaring and restoring library size …")
    denoised = np.square(data_mixed)

    # ``libsize`` contains the sum of √‑counts per cell; multiplying restores
    # the original count scale (mirroring the reference implementation).
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        denoised, libsize, axis=0
    )

    # ------------------------------------------------------------------
    # 9) Guard against negative or NaN entries (should not happen, but
    #    defensive programming is cheap)
    # ------------------------------------------------------------------
    if np.isnan(denoised).any() or (denoised < 0).any():
        warnings.warn(
            "Negative or NaN values encountered after denoising – "
            "clipping to zero.", RuntimeWarning
        )
        denoised = np.nan_to_num(denoised, nan=0.0, posinf=0.0, neginf=0.0)
        denoised[denoised < 0] = 0.0

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised.shape)

    return denoised
