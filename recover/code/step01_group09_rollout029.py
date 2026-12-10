def magic_denoise(
    X,
    *,
    knn=10,
    t=2,
    n_pca=30,
    solver="approximate",
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    verbose=False,
    scale_genes=True,
    min_gene_std=1e-2,
    alpha=0.5,
    vst="ft",
    offset=0.5,
):
    """
    Diffusion‑based denoising of a raw UMI count matrix (cells × genes).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, default 10
        Number of nearest neighbours for the affinity graph.
    t : int, default 2
        Diffusion time (i.e. number of applications of the Markov operator).
    n_pca : int or None, default 30
        Dimensionality of the PCA step inside ``graphtools.Graph``.  If the
        number of genes is ≤ ``n_pca`` the PCA step is omitted.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the Nyström approximation (fast) or the exact diffusion
        matrix.
    decay : float, default 1.0
        Distance‑decay exponent for the kernel.
    knn_max : int or None, default ``knn*5``
        Upper bound on the number of neighbours examined when building the
        graph.
    random_state : int, RandomState or None
        Seed for stochastic parts of the graph construction.
    n_jobs : int, default 2
        Number of parallel threads for graph construction.
    verbose : bool, default False
        Print progress information.
    scale_genes : bool, default True
        If True, divide each gene by its (robust) standard deviation after
        library‑size normalisation – this prevents highly variable genes from
        dominating the distance metric.
    min_gene_std : float, default 1e‑2
        Lower bound on per‑gene standard‑deviation to avoid extreme inflation.
    alpha : float in [0, 1], default 0.5
        Shrinkage weight for the original (scaled) matrix.  ``alpha=0`` gives
        the pure diffusion result, ``alpha=1`` returns the unchanged input.
    vst : {"ft", "sqrt"}, default "ft"
        Variance‑stabilising transform to use:
        * ``"ft"`` – Freeman‑Tukey (Anscombe) : ``sqrt(x + offset)``.
        * ``"sqrt"`` – simple square‑root.
    offset : float, default 0.5
        Offset added inside the square‑root when ``vst="ft"``.  The inverse
        transform subtracts the same offset.

    Returns
    -------
    denoised : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix – non‑negative and on the original
        count scale.
    """
    # ------------------------------------------------------------------ #
    # 1. Imports (inside the function – no side effects at import time)
    # ------------------------------------------------------------------ #
    import numpy as np
    import graphtools
    import scprep
    from scprep.utils import toarray, matrix_vector_elementwise_multiply

    # ------------------------------------------------------------------ #
    # 2. Basic sanity checks / conversion
    # ------------------------------------------------------------------ #
    X = toarray(X).astype(np.float64)          # dense float matrix, shape (cells, genes)
    if X.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional array (cells × genes)")

    n_cells, n_genes = X.shape
    if verbose:
        print("[magic_denoise] input shape:", X.shape)

    # ------------------------------------------------------------------ #
    # 3. Variance‑stabilising transform (VST) and library‑size normalisation
    # ------------------------------------------------------------------ #
    if vst == "ft":
        # Freeman‑Tukey / Anscombe transform (sqrt(count + offset))
        X_vst = np.sqrt(X + offset)
    elif vst == "sqrt":
        X_vst = np.sqrt(X)
    else:
        raise ValueError(f"Unsupported vst '{vst}'. Choose 'ft' or 'sqrt'.")

    # Normalise each cell to a total of 1 (the absolute scale is restored later)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )                                           # X_norm ∈ [0, 1], libsize shape (n_cells,)

    # ------------------------------------------------------------------ #
    # 4. Optional gene‑wise scaling (z‑score without centering)
    # ------------------------------------------------------------------ #
    if scale_genes:
        gene_std = X_norm.std(axis=0)
        gene_std = np.where(gene_std < min_gene_std, min_gene_std, gene_std)
        X_work = X_norm / gene_std               # scaled data used for graph construction
    else:
        gene_std = np.ones(n_genes, dtype=np.float64)
        X_work = X_norm

    # ------------------------------------------------------------------ #
    # 5. Graph construction (graphtools)
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 5

    # Omit PCA if the gene dimension is already small
    n_pca_use = None if (n_pca is not None and n_genes <= n_pca) else n_pca

    if verbose:
        print("[magic_denoise] building graph – knn:", knn,
              "knn_max:", knn_max, "decay:", decay,
              "n_pca:", n_pca_use)

    graph = graphtools.Graph(
        X_work,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # Markov diffusion operator (sparse)

    # ------------------------------------------------------------------ #
    # 6. Choose the data representation for diffusion
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        # Nyström low‑rank approximation – fast and memory‑efficient
        data = graph.data_nu
    else:
        # Exact diffusion – uses the full (or PCA‑reduced) data matrix
        data = graph.data

    # ------------------------------------------------------------------ #
    # 7. Diffusion (t applications of the Markov operator)
    # ------------------------------------------------------------------ #
    data_imputed = toarray(data)               # dense matrix (cells × features)
    if verbose:
        print("[magic_denoise] diffusion – t =", t)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # ------------------------------------------------------------------ #
    # 8. Inverse Nyström (if we used the approximate solver)
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------ #
    # 9. Shrink‑toward‑original (alpha mixing)
    # ------------------------------------------------------------------ #
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in the interval [0, 1]")
    if alpha > 0.0:
        # Original data in the same scaled space
        data_imputed = alpha * X_work + (1.0 - alpha) * data_imputed

    # ------------------------------------------------------------------ #
    # 10. Undo gene‑wise scaling
    # ------------------------------------------------------------------ #
    data_imputed = data_imputed * gene_std   # broadcast over rows

    # ------------------------------------------------------------------ #
    # 11. Undo library‑size normalisation (multiply each cell by its original
    #     sum of sqrt‑transformed counts)
    # ------------------------------------------------------------------ #
    # broadcasting: (n_cells, n_genes) * (n_cells, 1)
    data_imputed = data_imputed * libsize[:, None]

    # ------------------------------------------------------------------ #
    # 12. Inverse VST – back to the count scale
    # ------------------------------------------------------------------ #
    if vst == "ft":
        denoised = np.square(data_imputed) - offset
    else:   # vst == "sqrt"
        denoised = np.square(data_imputed)

    # ------------------------------------------------------------------ #
    # 13. Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------ #
    denoised[denoised < 0] = 0.0

    if verbose:
        total_counts = denoised.sum()
        print("[magic_denoise] finished – total denoised counts:", total_counts)

    return denoised
