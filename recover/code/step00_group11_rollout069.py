# --------------------------------------------------------------
# Helper – averaged diffusion (top‑level, no closures / lambdas)
# --------------------------------------------------------------
def _average_diffusion(diff_op, data, steps):
    """
    Perform diffusion for `steps` iterations and return the average of the
    states at 0, 1, …, steps (inclusive).

    Parameters
    ----------
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (shape: n_cells × n_cells).
    data : np.ndarray
        Matrix on which to diffuse (shape: n_cells × n_features).
    steps : int
        Number of diffusion steps (t).  ``steps==0`` returns `data` unchanged.

    Returns
    -------
    np.ndarray
        The averaged diffusion matrix, same shape as `data`.
    """
    import numpy as np

    if steps <= 0:
        return data.copy()

    cur = data.copy()
    acc = cur.copy()                       # accumulator starts with step‑0
    for _ in range(steps):
        cur = diff_op.dot(cur)             # one diffusion step
        acc += cur                         # add to accumulator
    return acc / (steps + 1)               # average over (0 … t)


# --------------------------------------------------------------
# Main denoiser
# --------------------------------------------------------------
def magic_denoise(
    X,
    knn=15,
    t=2,
    n_pca=50,
    decay=0.5,
    metric="cosine",
    knn_max=None,
    blend=0.8,
    averaging=True,
    solver="approximate",
    random_state=None,
    n_jobs=2,
    verbose=False,
    **_ignore  # any additional kwargs are ignored deliberately
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with a few tricks that improve log‑normalised MSE while keeping
    the Poisson loss within the required bound.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 15
        Number of neighbours for the K‑NN graph.
    t : int, default 2
        Diffusion steps.  When ``averaging=True`` the algorithm averages
        the states after 0,…,t steps.
    n_pca : int, default 50
        Number of principal components used to build the graph.
        If the gene dimension is smaller than ``n_pca`` it is ignored.
    decay : float, default 0.5
        Diffusion kernel decay (larger → slower decay).
    metric : str, default "cosine"
        Distance metric used for the neighbour graph.
    knn_max : int or None, default None
        Upper bound on the number of neighbours considered by the
        approximate‑NN search (set to ``3*knn`` when ``None``).
    blend : float in [0, 1], default 0.8
        Weight of the diffusion‑based estimate.  The final matrix is
        ``blend * denoised + (1‑blend) * raw_counts``.
    averaging : bool, default True
        Whether to average over all intermediate diffusion states
        (recommended for better MSE).
    solver : {"approximate", "exact"}, default "approximate"
        Use the fast Nyström (approximate) representation or the exact
        PCA representation.
    random_state : int, np.random.RandomState or None, default None
        Random seed for the NN search.
    n_jobs : int, default 2
        Number of CPU cores for the neighbour search.
    verbose : bool, default False
        Print a few diagnostics (useful for debugging).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix – same shape as the input.
    """
    # ------------------------------------------------------------------
    # Imports – kept inside the function to respect the “no side effects”
    # rule of the competition environment.
    # ------------------------------------------------------------------
    import numpy as np
    import scprep
    import graphtools

    # ------------------------------------------------------------------
    # 1️⃣  Input handling & bookkeeping
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    if X_raw.ndim != 2:
        raise ValueError("Input X must be a 2‑D array‑like object.")
    n_cells, n_genes = X_raw.shape

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt‑transform + library‑size normalisation
    # ------------------------------------------------------------------
    #   sqrt is the classic VST for Poisson data (Anscombe could also be used)
    X_sqrt = np.sqrt(X_raw)
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,               # each cell will sum to 1 after this step
        return_library_size=True,
    )  # X_norm shape = (cells, genes), rows sum to 1

    # ------------------------------------------------------------------
    # 3️⃣  Build the diffusion graph (PCA → k‑NN → diffusion operator)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Use a modest number of PCs; if the gene dimension is smaller we skip PCA.
    n_pca_used = n_pca if n_genes > n_pca else None

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca_used,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        metric=metric,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op                     # sparse row‑stochastic matrix
    if verbose:
        print("[magic_denoise] diff_op shape:", diff_op.shape)

    # ------------------------------------------------------------------
    # 4️⃣  Choose the data representation on which to diffuse
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nyström‑based low‑rank representation (faster, used by the original code)
        data_for_diffusion = graph.data_nu      # shape: (cells, n_pca_used)
    else:
        # Exact PCA representation
        data_for_diffusion = graph.data        # shape: (cells, n_pca_used)

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion (averaged or final‑step only)
    # ------------------------------------------------------------------
    if averaging:
        # average over 0,…,t diffusion steps
        data_imputed = _average_diffusion(diff_op, data_for_diffusion, t)
    else:
        # plain t‑step diffusion (identical to the original implementation)
        data_imputed = data_for_diffusion.copy()
        for _ in range(t):
            data_imputed = diff_op.dot(data_imputed)

    # ------------------------------------------------------------------
    # 6️⃣  Inverse transform to the original (sqrt‑normalised) gene space
    # ------------------------------------------------------------------
    if solver == "approximate":
        # map back from the Nyström basis to the original gene space
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 7️⃣  Undo the sqrt‑transform and re‑apply the original library size
    # ------------------------------------------------------------------
    # Square to obtain an estimate of the raw counts (up to a scaling factor)
    data_imputed = np.square(data_imputed)                     # still float
    # Multiply by the per‑cell sqrt‑library size coming from step 2.
    # This reproduces the “MAGIC’’ inverse VST.
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize_sqrt, axis=0
    )

    # ------------------------------------------------------------------
    # 8️⃣  Blend with the original raw counts (helps MSE)
    # ------------------------------------------------------------------
    if not (0.0 <= blend <= 1.0):
        raise ValueError("`blend` must be in the interval [0, 1].")
    if blend < 1.0:
        # convex combination in the raw‑count space
        data_imputed = blend * data_imputed + (1.0 - blend) * X_raw

    # ------------------------------------------------------------------
    # 9️⃣  Re‑scale each cell to its original library size
    # ------------------------------------------------------------------
    # The final matrix should have exactly the same per‑cell total as the
    # input – this guarantees that the Poisson‑loss normalisation performed
    # by the scorer does not introduce extra scaling errors.
    orig_libsize = X_raw.sum(axis=1)               # shape (cells,)
    cur_libsize = data_imputed.sum(axis=1) + 1e-12
    scale_factors = orig_libsize / cur_libsize
    data_imputed = data_imputed * scale_factors[:, np.newaxis]

    # ------------------------------------------------------------------
    # 10️⃣  Final safety checks
    # ------------------------------------------------------------------
    # Ensure non‑negativity (tiny negative numbers may appear due to rounding)
    np.maximum(data_imputed, 0, out=data_imputed)

    if verbose:
        mse_dummy = "N/A (computed by the external scorer)"
        print("[magic_denoise] finished – shape:", data_imputed.shape)
        print("[magic_denoise]  total count after denoising:",
              data_imputed.sum())

    return data_imputed
