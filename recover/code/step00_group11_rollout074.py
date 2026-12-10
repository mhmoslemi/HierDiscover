def magic_denoise(
    X,
    *,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    metric: str = "cosine",
    blend: float = 0.5,
    eps: float = 1e-12,
    verbose: bool = False,
):
    """Denoise a raw scRNA‑seq count matrix with a diffusion (MAGIC) operator.

    The function follows the “reversed‑normalisation” recipe that works well for the
    Poisson loss (the diffusion is performed on variance‑stabilised, library‑size‑normalised
    data).  In addition to the original MAGIC steps it

    * standardises each gene (zero‑mean, unit‑variance) before graph construction,
      which yields a more faithful neighbourhood geometry,
    * optionally blends the diffused matrix with the original (standardised) matrix,
      reducing over‑smoothing,
    * works with the fast Nystrom‑approximation (``solver='approximate'``) or the
      exact diffusion operator.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI count matrix.
    knn : int, default 15
        Number of nearest neighbours for the affinity graph.
    t : int, default 3
        Number of diffusion steps (power of the diffusion operator).
    n_pca : int, default 50
        If ``X`` has more genes than ``n_pca`` a PCA reduction of this size is performed
        internally by ``graphtools.Graph``.
    solver : {"approximate", "exact"}, default "approximate"
        Use the Nystrom low‑rank approximation (fast) or the exact diffusion matrix.
    decay : float, default 1.0
        Decay parameter of the Gaussian kernel used by ``graphtools``.
    knn_max : int or None, default None
        Upper bound for the neighbour search; if ``None`` it is set to ``3*knn``.
    random_state : int or None, default None
        Seed for reproducible graph construction.
    n_jobs : int, default 1
        Number of CPU cores used by the graph builder.
    metric : str, default "cosine"
        Distance metric for the graph (e.g. ``"euclidean"``, ``"cosine"``).
    blend : float in [0, 1], default 0.5
        Linear blend between the original, standardised data and the diffused data.
        ``0`` → no diffusion, ``1`` → pure diffusion.
    eps : float, default 1e-12
        Small constant to avoid division by zero.
    verbose : bool, default False
        If true, prints a few diagnostic messages.

    Returns
    -------
    denoised : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (continuous, non‑negative).  The output can be fed
        directly to the provided ``evaluate_mse`` and ``evaluate_poisson`` functions.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Basic preprocessing – sqrt‑transform and library‑size normalise
    # ------------------------------------------------------------------
    import numpy as np
    import graphtools
    import scprep

    # Convert to a dense float64 array (scprep handles sparse inputs as well)
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # 1. Variance‑stabilising square‑root transform
    X_sqrt = np.sqrt(X_arr)

    # 2. Library‑size normalisation to unit row‑sum (the “reverse” order)
    #    ``libsize`` stores the original per‑cell sum of the sqrt‑values.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )   # X_norm has rows that sum to 1

    # ------------------------------------------------------------------
    # 2️⃣  Gene‑wise standardisation (centering + scaling)
    # ------------------------------------------------------------------
    gene_mean = np.mean(X_norm, axis=0, keepdims=True)          # (1, n_genes)
    gene_std = np.std(X_norm, axis=0, keepdims=True) + eps    # avoid division by zero
    X_std = (X_norm - gene_mean) / gene_std                     # zero‑mean, unit‑var

    # ------------------------------------------------------------------
    # 3️⃣  Build the diffusion graph
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_std,
        n_pca=n_pca if X_std.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        metric=metric,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                     # (n_cells, n_cells) row‑stochastic

    # Choose the representation that will be diffused
    if solver == "approximate":
        data = graph.data_nu                     # Nyström low‑rank embedding
    else:
        # Full‑dimensional data (exact diffusion)
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    data_imp = scprep.utils.toarray(data)       # ensure a dense ndarray for the loop

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion (t steps of the Markov operator)
    # ------------------------------------------------------------------
    if t > 0:
        for _ in range(t):
            data_imp = diff_op.dot(data_imp)    # cheap matrix‑vector product

    # If we used the low‑rank approximation we have to map back to the original
    # gene space.
    if solver == "approximate":
        data_imp = graph.inverse_transform(data_imp, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Optional linear blend with the untouched, standardised matrix
    # ------------------------------------------------------------------
    if blend > 0.0:
        # ``X_std`` is the original (standardised) data; a convex combination
        # reduces the risk of over‑smoothing.
        data_imp = (1.0 - blend) * X_std + blend * data_imp

    # ------------------------------------------------------------------
    # 6️⃣  Undo the standardisation, the sqrt‑transform and re‑apply the
    #     original (sqrt‑based) library sizes.
    # ------------------------------------------------------------------
    # a) reverse gene‑wise z‑scoring
    X_norm_imp = data_imp * gene_std + gene_mean
    # b) enforce non‑negativity before squaring (tiny negatives can appear after
    #    the linear blend)
    X_norm_imp = np.clip(X_norm_imp, 0.0, None)

    # c) undo the sqrt variance stabilisation
    X_sqrt_imp = np.square(X_norm_imp)

    # d) restore the original per‑cell library sizes (the same scaling that the
    #    original MAGIC implementation uses)
    row_sum = X_sqrt_imp.sum(axis=1, keepdims=True) + eps
    scale = libsize[:, None] / row_sum
    denoised = X_sqrt_imp * scale

    if verbose:
        print("[magic_denoise] finished – shape:", denoised.shape)
        print("[magic_denoise] mean/var after denoising:",
              denoised.mean(), denoised.var())

    return denoised
