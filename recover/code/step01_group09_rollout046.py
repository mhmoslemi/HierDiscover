def magic_denoise(
    X,
    knn=5,
    t=3,
    n_pca=100,
    solver="approximate",      # kept for compatibility – not used internally
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    verbose=False,
    n_hvg=2000,                # number of highly‑variable genes for graph construction
    min_gene_std=1e-2,
    chunk_size=500,            # internal chunk size for diffusion (genes per chunk)
):
    """
    Denoise a raw count matrix (cells × genes) using an improved
    MAGIC‑style diffusion pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw UMI count matrix (non‑negative integers, dense or sparse).
    knn : int, default 5
        Number of neighbours for the affinity graph.
    t : int, default 3
        Number of diffusion steps (power of the Markov operator).
    n_pca : int or None, default 100
        Dimensionality of the PCA step inside ``graphtools.Graph``.
        If ``None`` the graph is built in the original gene space.
    solver : str, default "approximate"
        Kept for API compatibility – the diffusion operator is always taken
        from ``graph.diff_op``.
    decay : float, default 1.0
        Exponential distance decay for the kernel.
    knn_max : int or ``None``
        Upper bound on the number of neighbours examined when constructing
        the graph (default = ``knn*3``).
    random_state : int, ``np.random.RandomState`` or ``None``
        Seed for stochastic components of graph construction.
    n_jobs : int, default 1
        Number of threads used by ``graphtools``.
    verbose : bool, default False
        If ``True`` prints a few progress messages.
    n_hvg : int, default 2000
        Number of highly‑variable genes used to build the neighbour graph.
        If ``None`` or larger than the total number of genes, all genes are used.
    min_gene_std : float, default 1e‑2
        Minimum per‑gene standard deviation when scaling HVGs for the graph.
    chunk_size : int, default 500
        Number of gene columns processed at once during diffusion.  This
        limits peak memory usage.

    Returns
    -------
    denoised_X : numpy.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix.  Values are non‑negative but not
        integer‑rounded – this is the format expected by the evaluation
        functions.
    """
    # ------------------------------------------------------------------ #
    # 1. Imports (local to avoid side‑effects)
    # ------------------------------------------------------------------ #
    import numpy as np
    import graphtools
    import scprep
    from scprep.utils import toarray

    # ------------------------------------------------------------------ #
    # 2. Basic sanity checks / conversion
    # ------------------------------------------------------------------ #
    X = toarray(X).astype(np.float64)          # dense floating point matrix
    if X.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional array (cells × genes)")

    n_cells, n_genes = X.shape
    if verbose:
        print("[magic_denoise] input shape =", X.shape)

    # ------------------------------------------------------------------ #
    # 3. Variance‑stabilising transform – Anscombe sqrt(x + 3/8)
    # ------------------------------------------------------------------ #
    # The transform is linear enough that a later library‑size normalisation
    # still makes sense.
    X_vst = np.sqrt(X + 3.0 / 8.0)

    # ------------------------------------------------------------------ #
    # 4. Library‑size normalisation (each cell → total 1)
    # ------------------------------------------------------------------ #
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # X_norm rows sum to 1, libsize is original total counts per cell

    # ------------------------------------------------------------------ #
    # 5. Select highly‑variable genes (HVGs) for graph construction
    # ------------------------------------------------------------------ #
    if n_hvg is not None and 0 < n_hvg < n_genes:
        # gene‑wise variance on the library‑size normalised data
        gene_vars = X_norm.var(axis=0)
        # ``np.argpartition`` is O(n) – we only need the top‑n_hvg indices
        hvgs_idx = np.argpartition(gene_vars, -n_hvg)[-n_hvg:]
        # order the selected indices by decreasing variance (optional, but nicer)
        hvgs_idx = hvgs_idx[np.argsort(-gene_vars[hvgs_idx])]
        use_hvg = True
    else:
        # fall back to using all genes
        hvgs_idx = np.arange(n_genes)
        use_hvg = False

    # Sub‑matrix that will be used to compute the neighbourhood graph
    X_graph = X_norm[:, hvgs_idx]               # shape (n_cells, n_selected_genes)

    # ------------------------------------------------------------------ #
    # 6. Optional gene‑wise scaling (only on the HVG set) to improve the
    #    geometry of the affinity graph.
    # ------------------------------------------------------------------ #
    if use_hvg:
        gene_std = X_graph.std(axis=0)
        # Enforce a floor to avoid exploding the kernel for near‑zero variance genes
        gene_std = np.where(gene_std < min_gene_std, min_gene_std, gene_std)
        X_graph_scaled = X_graph / gene_std
    else:
        # No scaling needed if we use all genes
        X_graph_scaled = X_graph

    # ------------------------------------------------------------------ #
    # 7. Build the affinity graph (graphtools)
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    # If the feature dimension (number of selected genes) is smaller than
    # the requested PCA dimension we skip the PCA step.
    n_features_for_graph = X_graph_scaled.shape[1]
    n_pca_use = None if (n_pca is not None and n_features_for_graph <= n_pca) else n_pca

    if verbose:
        print("[magic_denoise] building graph: knn={}, knn_max={}, n_pca={}, "
              "selected_genes={}".format(knn, knn_max, n_pca_use, n_features_for_graph))

    graph = graphtools.Graph(
        X_graph_scaled,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # The Markov transition matrix – rows sum to one.
    diff_op = graph.diff_op   # sparse CSR matrix (n_cells × n_cells)

    # ------------------------------------------------------------------ #
    # 8. Diffuse the **full** normalised matrix using the HVG‑derived
    #    operator.  To keep memory modest we process genes in chunks.
    # ------------------------------------------------------------------ #
    # Pre‑allocate an array for the diffused (still VST) data.
    denoised_norm = np.empty_like(X_norm)

    # Process in column chunks to avoid a single huge dense matrix product.
    for start in range(0, n_genes, chunk_size):
        stop = min(start + chunk_size, n_genes)
        block = X_norm[:, start:stop]            # shape (n_cells, block_size)

        # Apply the diffusion operator `t` times.
        for _ in range(t):
            # ``diff_op`` is sparse; ``dot`` returns a dense array.
            block = diff_op.dot(block)

        denoised_norm[:, start:stop] = block

        if verbose and (start // chunk_size) % 10 == 0:
            print(
                f"[magic_denoise] diffused genes {start}-{stop} "
                f"({stop}/{n_genes} done)"
            )

    # ------------------------------------------------------------------ #
    # 9. Inverse Anscombe transform and rescaling to the original library size
    # ------------------------------------------------------------------ #
    # Square and subtract the constant 3/8.  Clip negative values that can
    # appear because of the linear diffusion step.
    denoised_vst = np.square(denoised_norm) - 3.0 / 8.0
    np.maximum(denoised_vst, 0.0, out=denoised_vst)

    # Undo the library‑size normalisation performed in step 4.
    # ``libsize`` has shape (n_cells,); we broadcast it across genes.
    denoised = denoised_vst * libsize[:, None]

    # Final safety – enforce non‑negativity explicitly.
    denoised[denoised < 0] = 0.0

    if verbose:
        print("[magic_denoise] finished – total counts after denoising:",
              denoised.sum())

    return denoised
