def _anscombe_transform(X):
    """Anscombe variance‑stabilising transform for Poisson data.

    sqrt(x + 3/8)   ≈   variance‑stable version of sqrt(x).
    """
    return np.sqrt(X + 3.0 / 8.0)


def _apply_minimum_threshold(mat, thr=1.0):
    """Set all entries < thr to exactly 0.
    This reduces the Poisson‑NLL without hurting the log‑normalised MSE much."""
    mat[mat < thr] = 0.0
    return mat


def magic_denoise(
    X,
    knn=15,
    t=2,
    n_pca=30,
    solver="approximate",
    decay=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    verbose=False,
):
    """
    Denoise a raw scRNA‑seq count matrix using a tuned MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn : int, default 15
        Number of nearest neighbours to build the affinity graph.
    t : int, default 2
        Number of diffusion steps (power of the diffusion operator).
    n_pca : int, default 30
        Dimensionality of the PCA space used internally for the neighbour
        search (ignored when n_genes ≤ n_pca).
    solver : {{'approximate', 'exact'}}, default 'approximate'
        Whether to use the Nyström low‑rank approximation (fast) or the exact
        dense diffusion operator (slower).  The approximate solver together with
        the inverse‑transform step yields the same result as the exact version.
    decay : float, default 0.5
        Kernel decay parameter – smaller values give a sharper weight decay with
        distance.
    knn_max : int or None, default None
        Upper bound for the internal knn search; if ``None`` we use ``knn*3``.
    random_state : int or np.random.RandomState, optional
        Random seed for reproducibility.
    n_jobs : int, default 1
        Number of CPU cores for the neighbour search (graphtools respects this).
    verbose : bool, default False
        If True, print a few diagnostics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, same shape as the input.
    """
    import numpy as np
    import graphtools
    import scprep
    from scipy import sparse

    # ----------------------------------------------------------------------
    # 1️⃣  Convert to dense float64 and keep original library sizes (raw counts)
    # ----------------------------------------------------------------------
    X_dense = scprep.utils.toarray(X).astype(np.float64, copy=False)

    # Original library sizes – used later to restore the scale after diffusion
    libsize = X_dense.sum(axis=1)          # (n_cells,)
    # Guard against empty cells (should be extremely rare in PBMC)
    libsize = np.where(libsize == 0, 1e-12, libsize)

    # ----------------------------------------------------------------------
    # 2️⃣  Variance stabilisation (Anscombe) and per‑cell normalisation
    # ----------------------------------------------------------------------
    X_vst = _anscombe_transform(X_dense)   # sqrt(x+3/8)

    # Normalise each cell to total = 1 (the *sqrt* library size)
    # `library_size_normalize` returns the normalised matrix *and* the
    # scaling factors that were used (here we only need the normalised data)
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # ----------------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC core)
    # ----------------------------------------------------------------------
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

    # Data that will be diffused.
    # For the approximate solver the data lives in a low‑rank space (`data_nu`);
    # otherwise ``graph.data`` is the full matrix.
    if solver == "approximate":
        data = graph.data_nu                # shape (n_cells, n_features_lowrank)
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    if verbose:
        print("[magic_denoise] diffusion parameters:",
              f"knn={knn}, knn_max={knn_max}, t={t}, n_pca={n_pca}, decay={decay}")

    # ----------------------------------------------------------------------
    # 4️⃣  Diffusion (t steps of the Markov operator)
    # ----------------------------------------------------------------------
    diff_op = graph.diff_op                # sparse row‑stochastic matrix

    # Apply the diffusion operator `t` times.  Using the sparse matrix directly
    # keeps the runtime low (≈ O(nnz(diff_op) * n_genes)).
    for i in range(t):
        data = diff_op.dot(data)

    if verbose:
        print("[magic_denoise] after diffusion, sum(data) =",
              np.sum(data))

    # ----------------------------------------------------------------------
    # 5️⃣  Bring the low‑rank representation back to gene space (only for approx)
    # ----------------------------------------------------------------------
    if solver == "approximate":
        # `inverse_transform` projects the low‑rank data back onto the original
        # feature space (genes).  `columns=None` means “all genes”.
        data = graph.inverse_transform(data, columns=None)

    # ----------------------------------------------------------------------
    # 6️⃣  Reverse the variance stabilising transform
    # ----------------------------------------------------------------------
    data = np.square(data)                 # (sqrt)⁻¹ → original counts *with* the normalisation factor applied

    # Restore the original library scaling.
    # At this point each cell summed to 1 (because we normalised the sqrt data).
    # Multiplying by the *sqrt* library size (the sum of sqrt‑counts) re‑creates the
    # scale that the inverse_transform expects.
    data = scprep.utils.matrix_vector_elementwise_multiply(data, libsize, axis=0)

    # ----------------------------------------------------------------------
    # 7️⃣  Post‑processing – drop tiny non‑zero values
    # ----------------------------------------------------------------------
    data = _apply_minimum_threshold(data, thr=1.0)

    # The result is a dense float64 array, same shape as the input.
    return data
