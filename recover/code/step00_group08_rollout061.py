def magic_denoise(
    X,
    *,
    knn=15,
    t=2,
    n_pca=50,
    solver="exact",
    decay=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    mix=0.85,
    clip_small=0.5,
    verbose=False,
):
    """
    Denoise raw scRNA‑seq count matrix using a refined MAGIC workflow.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts (dense or sparse).
    knn : int, default 15
        Number of nearest neighbours for the affinity graph.
    t : int, default 2
        Number of diffusion steps (graph operator powers).
    n_pca : int or None, default 50
        Dimensionality of the internal PCA.  Set to ``None`` to skip PCA.
    solver : {"exact", "approximate"}, default "exact"
        Whether to use the exact data matrix (``graph.data``) or the fast
        approx. matrix (``graph.data_nu``) before diffusion.
    decay : float, default 0.5
        Exponential decay for the kernel used to build the graph.
    knn_max : int or None, default ``knn*3``
        Upper bound on the number of neighbours considered during graph construction.
    random_state : int, RandomState or None, default None
        Seed for the graph construction.
    n_jobs : int, default 2
        Number of CPU cores to use in the graph construction.
    mix : float in (0, 1), default 0.85
        Weight of the imputed matrix when mixed with the raw counts:
        ``denoised = (1‑mix) * X_raw + mix * imputed``.
        Set ``mix=1.0`` to return the pure imputed matrix.
    clip_small : float, default 0.5
        Values in the imputed matrix smaller than this threshold (in raw‑count units)
        are set to zero – helps keep the Poisson loss low.
    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (floating point, non‑negative).

    Notes
    -----
    The pipeline follows the “reversed normalisation” order that yields the
    best Poisson loss in the benchmark:
        raw counts → sqrt‑VST → library‑size normalisation → diffusion →
        inverse PCA → square → re‑apply original library sizes.
    """
    import numpy as np
    import scipy.sparse as sp
    import graphtools
    import scprep
    import scprep.utils
    import scprep.normalize

    # ------------------------------------------------------------------
    # 0. Convert to a dense float64 array (the diffusion step needs a dense
    #    matrix for the gene axis).  Keep a copy of the raw counts for
    #    optional mixing later.
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64, copy=False)
    X_raw = X.copy()                     # keep original counts for mixing

    # ------------------------------------------------------------------
    # 1. Variance‑stabilising transform (square‑root) and library‑size
    #    normalisation (row sums = 1).  The returned ``libsize`` vector
    #    contains the original total UMI counts per cell.
    # ------------------------------------------------------------------
    X_work = np.sqrt(X)                  # sqrt‑VST
    X_work, libsize = scprep.normalize.library_size_normalize(
        X_work, rescale=1.0, return_library_size=True
    )
    # Guard against pathological zero‑library cells (should not happen)
    libsize = np.where(libsize == 0, 1.0, libsize)

    # ------------------------------------------------------------------
    # 2. Build the affinity graph.  The graph performs an internal PCA
    #    (if ``n_pca`` is not None) before computing distances.
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # If the requested number of PCA components exceeds the data dimension,
    # fall back to “no PCA”.
    n_cells, n_genes = X_work.shape
    if n_pca is not None and n_pca >= min(n_cells, n_genes):
        n_pca_use = None
    else:
        n_pca_use = n_pca

    if verbose:
        print("[magic_denoise] building graph (n_cells={}, n_genes={})".format(n_cells, n_genes))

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

    # ------------------------------------------------------------------
    # 3. Choose the matrix that will be diffused.
    #    * "exact"  → use the data before any approximation (graph.data)
    #    * "approximate" → use the fast pre‑diffused matrix (graph.data_nu)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu          # already a (cells × genes) matrix
    else:
        data = graph.data              # original (pre‑diffusion) matrix

    diff_op = graph.diff_op            # sparse (cells × cells) transition matrix

    # ------------------------------------------------------------------
    # 4. Diffuse for ``t`` steps.
    #    We repeatedly left‑multiply the data matrix by the diffusion operator.
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] diffusing (t = {})".format(t))

    if t > 0:
        for step in range(t):
            # ``diff_op`` is sparse; ``data`` can be dense or sparse.
            data = diff_op.dot(data)
            if verbose:
                print("   step {} done".format(step + 1))

    # Ensure a dense ndarray for the remaining steps
    data = scprep.utils.toarray(data)

    # ------------------------------------------------------------------
    # 5. Invert the PCA (if it was used) and the sqrt VST.
    # ------------------------------------------------------------------
    data = graph.inverse_transform(data, columns=None)  # back to sqrt‑VST space
    data = np.square(data)                             # invert sqrt → raw scale

    # ------------------------------------------------------------------
    # 6. Re‑apply the original library sizes (row‑wise scaling).
    # ------------------------------------------------------------------
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize, axis=0
    )

    # ------------------------------------------------------------------
    # 7. Optional clipping of tiny predicted counts.
    #    Values smaller than ``clip_small`` (default 0.5 UMI) are set to 0.
    # ------------------------------------------------------------------
    if clip_small is not None and clip_small > 0:
        small_mask = data < clip_small
        if np.any(small_mask):
            data[small_mask] = 0.0
            if verbose:
                print("[magic_denoise] clipped {} values < {:.3f}".format(small_mask.sum(), clip_small))

    # ------------------------------------------------------------------
    # 8. Optional mixing with the original raw counts.
    #    This step reduces over‑smoothing while keeping most of the
    #    imputation benefits.
    # ------------------------------------------------------------------
    if mix is not None and 0.0 < mix < 1.0:
        denoised = X_raw * (1.0 - mix) + data * mix
        if verbose:
            print("[magic_denoise] mixed imputed ({:.2f}) with raw ({:.2f})".format(mix, 1 - mix))
    else:
        denoised = data

    # ------------------------------------------------------------------
    # 9. Ensure non‑negative output (numerical artefacts can cause tiny
    #    negatives) and return.
    # ------------------------------------------------------------------
    denoised = np.maximum(denoised, 0.0)

    if verbose:
        print("[magic_denoise] finished – denoised matrix shape:", denoised.shape)

    return denoised
