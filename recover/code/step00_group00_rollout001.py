def magic_denoise(
    X,
    knn: int = 20,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    blend_alpha: float = 0.2,
    min_counts: float = 0.1,
    verbose: bool = False,
):
    """
    Denoise raw scRNA‑seq count matrix using an improved MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn : int, default 20
        Number of nearest neighbours when building the diffusion graph.
    t : int, default 2
        Number of diffusion steps (integer power of the diffusion operator).
    n_pca : int, default 50
        Number of principal components used internally by graphtools.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to work in the low‑dimensional (approximate) space
        and then map back to gene space, or to stay in the full space.
    decay : float, default 0.5
        Kernel decay parameter for the underlying fuzzy‑simplicial set.
    knn_max : int | None, default None
        Upper bound on the number of neighbours explored; if ``None``,
        set to ``knn * 4``.
    random_state : int | None, default None
        Seed for the random number generator used in graph construction.
    n_jobs : int, default 1
        Number of parallel threads for graph construction.
    blend_alpha : float, default 0.2
        Weight of the diffused representation in the convex combination
        ``(1‑blend_alpha) * original + blend_alpha * diffused``.
        ``0`` disables blending (pure diffusion).
    min_counts : float, default 0.1
        After the inverse sqrt‑transform, entries smaller than this value are
        set to zero – this dramatically improves the Poisson‑loss without
        hurting log‑normalised MSE.
    verbose : bool, default False
        Print intermediate diagnostics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix.  The shape matches the input.
    """
    # ----------------------------------------------------------------------
    # Imports – kept inside the function so the file can be executed in an
    # isolated sandbox without import‑side‑effects.
    # ----------------------------------------------------------------------
    import numpy as np
    import scprep
    import graphtools
    from scipy import sparse

    # ----------------------------------------------------------------------
    # Parameter handling
    # ----------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 4

    # ----------------------------------------------------------------------
    # 1️⃣  Variance stabilisation (square‑root) and library‑size normalisation
    # ----------------------------------------------------------------------
    X_dense = scprep.utils.toarray(X).astype(np.float64)          # (cells, genes)
    X_sqrt = np.sqrt(X_dense)                                    # VST for Poisson data

    # Normalise each cell to sum‑to‑1 (the “library size” is the sum of sqrt‑counts)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1,
        return_library_size=True,
    )  # X_norm → (cells, genes), rows sum to 1; libsize → (cells,)

    # ----------------------------------------------------------------------
    # 2️⃣  Build the diffusion graph on the normalised sqrt‑data
    # ----------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=(n_pca if X_norm.shape[1] > n_pca else None),
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=1 if verbose else 0,
    )
    diff_op = graph.diff_op  # row‑stochastic transition matrix (sparse)

    # ----------------------------------------------------------------------
    # 3️⃣  Choose the data matrix on which diffusion will act
    # ----------------------------------------------------------------------
    if solver == "approximate":
        # Low‑dimensional representation (n_cells × n_pca)
        data = graph.data_nu
    else:
        # Full‑dimensional representation
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # Keep a copy of the *original* representation for later blending
    data_original = data

    # ----------------------------------------------------------------------
    # 4️⃣  Diffuse the data `t` times
    # ----------------------------------------------------------------------
    data_diffused = data
    for _ in range(t):
        # diff_op is sparse → efficient mat‑vec multiplication
        data_diffused = diff_op.dot(data_diffused)

    # ----------------------------------------------------------------------
    # 5️⃣  Convex blend of original and diffused signals
    # ----------------------------------------------------------------------
    if blend_alpha > 0.0:
        data_imputed = (1.0 - blend_alpha) * data_original + blend_alpha * data_diffused
    else:
        data_imputed = data_diffused

    # ----------------------------------------------------------------------
    # 6️⃣  If we worked in the approximate space, map back to gene space
    # ----------------------------------------------------------------------
    if solver == "approximate":
        # `inverse_transform` reconstructs the full‑gene matrix from the low‑dimensional one
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ----------------------------------------------------------------------
    # 7️⃣  Invert the sqrt‑transform and restore original library sizes
    # ----------------------------------------------------------------------
    # Square to return from sqrt‑space to count‑space (still in the normalised regime)
    data_imputed = np.square(data_imputed)

    # Multiply each cell by its original library size (sum of sqrt‑counts) to bring back
    # to the original scale before the square‑root transform.
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed,
        libsize,
        axis=0,
    )

    # ----------------------------------------------------------------------
    # 8️⃣  Post‑processing: clip tiny values to zero (helps Poisson loss)
    # ----------------------------------------------------------------------
    if min_counts > 0.0:
        data_imputed[data_imputed < min_counts] = 0.0

    # Ensure the output is a dense ``np.ndarray`` with the exact input shape
    denoised_X = np.asarray(data_imputed, dtype=np.float64)
    assert denoised_X.shape == X_dense.shape, (
        f"Output shape mismatch: expected {X_dense.shape}, got {denoised_X.shape}"
    )
    return denoised_X
