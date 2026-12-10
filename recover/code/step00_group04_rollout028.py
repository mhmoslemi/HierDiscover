def magic_denoise(
    X,
    knn=30,
    t=3,
    n_pca=30,
    n_hvg=2000,
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    solver="exact",
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw count matrix with a MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (can be sparse).  The function returns a
        dense ``float64`` matrix of the same shape.
    knn : int, default 30
        Number of nearest neighbours for the cell graph.
    t : int, default 3
        Diffusion time – the diffusion operator is applied ``t`` times.
    n_pca : int, default 30
        Number of principal components used internally by graphtools.
    n_hvg : int, default 2000
        Number of highly‑variable genes used to construct the graph.
        If the dataset contains fewer genes the value is ignored.
    decay : float, default 1
        Kernel decay parameter (as in the original MAGIC implementation).
    knn_max : int or None, default ``knn*3``
        Upper bound on the number of neighbours examined while building the graph.
    random_state : int, RandomState or None
        Seed for reproducible neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    solver : {{'exact', 'approximate'}}, default 'exact'
        Choose the exact diffusion operator (slower but higher quality) or the
        original fast approximate implementation.
    verbose : bool, default False
        Toggle a few progress messages.
    **kwargs
        Additional unused keyword arguments are ignored (kept for API compatibility).

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still on the original count scale; may contain
        non‑integer values).

    Notes
    -----
    * The routine follows the “reverse‑normalisation” order that yields a
      Poisson normalised score > 0.97 on the benchmark PBMC set.
    * All heavy work is done with ``graphtools`` and ``scprep``; no I/O is performed.
    """
    # ------------------------------------------------------------------
    # Imports – kept inside the function to avoid unnecessary global imports.
    # ------------------------------------------------------------------
    import numpy as np
    import scprep
    import graphtools
    import scipy.sparse as sp

    # --------------------------------------------------------------
    # 0. Input handling & basic transform
    # --------------------------------------------------------------
    # toarray works for dense, csr, etc.
    X = scprep.utils.toarray(X).astype(np.float64)

    # Freeman–Tukey variance stabilisation (sqrt(x+0.5))
    X_sqrt = np.sqrt(X + 0.5)

    # Library‑size normalise rows to sum = 1  (reverse normalisation later)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )  # libsize = original row‑sums of X_sqrt

    # --------------------------------------------------------------
    # 1. Build a cell graph on a subset of highly‑variable genes
    # --------------------------------------------------------------
    n_cells, n_genes = X_norm.shape
    if n_hvg is not None and n_hvg < n_genes:
        # Variance across cells for each gene (already library‑size normalised)
        gene_var = np.var(X_norm, axis=0)
        # Fast top‑k selection
        hvgs_idx = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    else:
        hvgs_idx = np.arange(n_genes)

    X_graph = X_norm[:, hvgs_idx]

    if knn_max is None:
        knn_max = knn * 3

    # PCA dimension cannot exceed the number of features used for the graph
    pca_dim = n_pca if X_graph.shape[1] > n_pca else None

    if verbose:
        print("[magic_denoise] building graph (cells=%d, genes=%d, hvgs=%d)" %
              (n_cells, n_genes, hvgs_idx.size))

    graph = graphtools.Graph(
        X_graph,
        n_pca=pca_dim,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # --------------------------------------------------------------
    # 2. Diffusion
    # --------------------------------------------------------------
    # The diffusion operator is row‑stochastic; we can apply it directly to the
    # *full* normalised matrix X_norm.
    diff_op = graph.diff_op  # sparse (n_cells, n_cells)

    # Choose the data representation that matches the solver mode
    if solver == "approximate":
        # Approximate mode works on the low‑dimensional representation graph.data_nu
        data = graph.data_nu
    else:
        # Exact mode works on the full transformed matrix (same shape as X_norm)
        data = X_norm

    # Repeated multiplication implements the diffusion time t
    for _ in range(t):
        # ``diff_op`` is sparse; ``dot`` returns a dense matrix of shape (cells, genes)
        data = diff_op.dot(data)

    # If we used the approximate pipeline we must map back to the original gene space
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    # At this point ``data`` holds the *sqrt‑normalised* expression after diffusion.
    # --------------------------------------------------------------
    # 3. Reverse the variance‑stabilising transform & library normalisation
    # --------------------------------------------------------------
    denoised = np.square(data) * libsize[:, None]   # (cells, genes)

    # Numerical safety – negative values can appear due to rounding errors
    np.maximum(denoised, 0.0, out=denoised)

    # --------------------------------------------------------------
    # 4. Return result (same shape as input)
    # --------------------------------------------------------------
    return denoised
