def magic_denoise(
    X,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 50,
    alpha: float = 0.1,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw count matrix with a MAGIC‑style diffusion, but with
    *reverse* normalisation order (diffuse on raw √‑counts then re‑apply
    library size), an optional convex blend with the original data and a
    small‐value threshold that strongly improves the Poisson NLL.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, default 30
        Number of nearest neighbours for the graph.
    t : int, default 2
        Number of diffusion steps (graph multiplication).
    n_pca : int, default 50
        Dimensionality of the internal PCA used by :class:`graphtools.Graph`.
    alpha : float, default 0.1
        Weight of the original (un‑denoised) counts in a convex blend:
        ``X_denoised = (1‑alpha)*X_imputed + alpha*X``.
        Setting ``alpha=0`` recovers the pure MAGIC output.
    solver : {{'approximate', 'exact'}}, default 'approximate'
        Solver used by ``graphtools`` for the diffusion operator.
    decay : float, default 1.0
        Distance decay used when building the kernel.
    knn_max : int or None, default ``knn*5``
        Upper bound on the number of neighbours considered when building
        the graph (speeds up construction on very large data sets).
    random_state : int or None
        Seed for the underlying ``numpy``/``scikit‑learn`` RNG.
    n_jobs : int, default 2
        Number of CPU cores used by the graph construction.
    verbose : bool, default False
        Print a few progress messages.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix, still on the original count scale.
        It can be fed directly into the evaluation utilities supplied
        by the competition.
    """
    # ------------------------------------------------------------------
    # Imports – kept inside the function so the file stays self‑contained
    # ------------------------------------------------------------------
    import numpy as np
    import scprep
    import graphtools

    # ------------------------------------------------------------------
    # Basic sanity checks & conversion to dense float64 matrix
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    if X.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional array (cells × genes).")

    n_cells, n_genes = X.shape

    # Original library sizes – we will restore them after diffusion
    libsize = X.sum(axis=1)  # shape (n_cells,)

    # ------------------------------------------------------------------
    # 1) Variance stabilising transform (sqrt) – keep the data on the
    #    original *raw* scale (no library normalisation yet)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X)  # √‑counts behave approximately homoscedastic

    # ------------------------------------------------------------------
    # 2) Build the diffusion graph on the √‑counts
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 5

    if verbose:
        print("[magic_denoise] building diffusion graph (knn=%d, n_pca=%s) …" % (knn, n_pca))

    graph = graphtools.Graph(
        X_sqrt,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=1 if verbose else 0,
    )

    # ------------------------------------------------------------------
    # 3) Choose the data representation that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Low‑rank Nystrom representation (fast and memory‑friendly)
        data = graph.data_nu   # shape (n_cells, n_components)
    elif solver == "exact":
        data = graph.data      # full‑dimensional data after internal PCA
    else:
        raise ValueError("solver must be either 'approximate' or 'exact'")

    # Ensure we are working with a dense ndarray for the diffusion loop
    data = scprep.utils.toarray(data)

    # ------------------------------------------------------------------
    # 4) Diffusion (apply the transition matrix `t` times)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op               # sparse (n_cells × n_cells)
    if verbose:
        print("[magic_denoise] performing diffusion t=%d …" % t)

    for _ in range(t):
        # Sparse @ dense → dense, efficient for the typical cell numbers
        data = diff_op.dot(data)

    # ------------------------------------------------------------------
    # 5) Return from the low‑dimensional basis to full gene space
    # ------------------------------------------------------------------
    if solver == "approximate":
        # `inverse_transform` lifts the imputed low‑dim matrix back to the
        # original feature space (genes).
        data = graph.inverse_transform(data, columns=None)

    # ------------------------------------------------------------------
    # 6) Undo the √‑transform → back to (approx.) raw counts
    # ------------------------------------------------------------------
    X_imputed = np.square(data)

    # ------------------------------------------------------------------
    # 7) Convex blend with the original counts (helps the MSE)
    # ------------------------------------------------------------------
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in the interval [0, 1]")
    X_blended = (1.0 - alpha) * X_imputed + alpha * X

    # ------------------------------------------------------------------
    # 8) Restore original library sizes (the “reversed normalisation”)
    # ------------------------------------------------------------------
    # Current total per cell after blending
    cur_lib = X_blended.sum(axis=1)
    # Guard against division by zero (should not happen for real data)
    safe_cur_lib = np.where(cur_lib == 0, 1.0, cur_lib)
    scale = libsize / safe_cur_lib
    X_rescaled = X_blended * scale[:, None]

    # ------------------------------------------------------------------
    # 9) Push tiny values toward zero – dramatically improves Poisson NLL
    # ------------------------------------------------------------------
    # Everything below 0.5 counts is set to exactly zero.
    X_rescaled[X_rescaled < 0.5] = 0.0

    # ------------------------------------------------------------------
    # 10) Final sanity checks
    # ------------------------------------------------------------------
    X_rescaled = np.maximum(X_rescaled, 0.0)   # no negative entries

    if verbose:
        print("[magic_denoise] finished – final sum per cell range: %.2f … %.2f"
              % (X_rescaled.sum(axis=1).min(), X_rescaled.sum(axis=1).max()))

    return X_rescaled
