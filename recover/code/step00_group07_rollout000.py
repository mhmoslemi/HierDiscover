def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based
    approach (MAGIC‑style) with a Freeman–Tukey variance stabilising
    transform.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose : see
        description above.
    solver : {"approximate", "exact"}
        ``"approximate"`` uses the fast low‑rank representation
        (default). ``"exact"`` works with the full graph data matrix.
    **kwargs : dict
        Additional arguments are ignored – they are accepted so that the
        function can be called with a superset of parameters.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix.  Values are continuous,
        not rounded to integers – this is the format expected by the
        provided evaluation functions.
    """
    # -----------------------------------------------------------------
    # Imports (kept inside the function so the file can be executed in
    # a clean environment).
    # -----------------------------------------------------------------
    import numpy as np
    import graphtools
    import scprep

    # -----------------------------------------------------------------
    # 1)  Input handling & Freeman‑Tukey VST
    # -----------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    # Freeman–Tukey: sqrt(x + 3/8)
    offset = 3.0 / 8.0
    X_vst = np.sqrt(X + offset)

    # -----------------------------------------------------------------
    # 2)  Library‑size normalisation (sum = 1 per cell) – keep the scaling.
    # -----------------------------------------------------------------
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # -----------------------------------------------------------------
    # 3)  Build the neighbour graph.
    # -----------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Graph construction (PCA is performed internally if n_pca is given)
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

    # The diffusion operator (row‑stochastic Markov matrix)
    diff_op = graph.diff_op

    # -----------------------------------------------------------------
    # 4)  Select the data matrix that will be diffused.
    # -----------------------------------------------------------------
    if solver == "approximate":
        # low‑rank approximation of the data matrix (used in the original magic)
        data = graph.data_nu
    else:
        # exact data (full‑dimensional)
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # -----------------------------------------------------------------
    # 5)  Diffusion (t steps).  We keep everything sparse – no dense
    #     matrix powers – because PBMC can have >10 k cells.
    # -----------------------------------------------------------------
    data_imputed = scprep.utils.toarray(data)  # dense for the math below
    for _ in range(t):
        # diff_op is a scipy sparse matrix; the dot product returns dense output.
        data_imputed = diff_op.dot(data_imputed)

    # -----------------------------------------------------------------
    # 6)  Inverse transform back to the original scale.
    # -----------------------------------------------------------------
    if solver == "approximate":
        # Inverse the low‑rank representation (maps back to the VST space)
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # Inverse Freeman–Tukey: (y² – 3/8).  Clip negatives to zero.
    data_imputed = np.maximum(0.0, np.square(data_imputed) - offset)

    # -----------------------------------------------------------------
    # 7)  Re‑apply the original library sizes (undo the per‑cell scaling).
    # -----------------------------------------------------------------
    # libsize has shape (n_cells, 1) after library_size_normalize
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    if verbose:
        # Very light diagnostics – safe for the time budget.
        print("[magic_denoise]  after diffusion   sum =", data_imputed.sum())
        print("[magic_denoise]  final denoised    sum =", denoised.sum())

    return denoised
