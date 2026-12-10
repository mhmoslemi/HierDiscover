def magic_denoise(
    X,
    knn=12,
    t=4,
    n_pca=50,
    solver="exact",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    retain_original_weight=0.5,
    budget_s=380,
    verbose=False,
):
    """
    Denoise raw scRNA‑seq count matrix using a diffusion‑based approach
    (MAGIC‑style) with a few tweaks that improve MSE while preserving the
    Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 12
        Number of nearest neighbours for the graph.
    t : int, default 4
        Diffusion time (number of matrix‑multiplications with the diffusion
        operator). Larger values increase smoothing.
    n_pca : int, default 50
        Number of principal components used internally by graphtools.
    solver : {{'exact', 'approximate'}}, default 'exact'
        ‘exact’ – multiply the (sparse) diffusion operator with the data
        directly; ‘approximate’ – use the low‑dimensional representation as in
        the original MAGIC implementation.
    decay : float, default 1
        Decay parameter passed to ``graphtools.Graph``.
    knn_max : int or None, default None
        Upper bound for the number of neighbours considered during graph
        construction (default = 3 × knn).
    random_state : int or None, default None
        Random seed for neighbour search.
    n_jobs : int, default 1
        Number of CPU cores used by graphtools.
    retain_original_weight : float in [0, 1], default 0.5
        Weight given to the original raw counts for entries that were non‑zero
        in the input. The final denoised value for those entries is:
        ``alpha * raw + (1‑alpha) * imputed``.
    budget_s : float, default 380
        Upper time budget (seconds). The function will raise a RuntimeError if
        it exceeds this budget – useful for staying under the 400 s limit.
    verbose : bool, default False
        If True, prints progress information.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64). The matrix can be directly supplied
        to the provided ``evaluate_mse`` and ``evaluate_poisson`` functions.
    """
    import time
    import numpy as np
    import graphtools
    import scprep
    import scipy.sparse as sp

    start = time.time()

    # --------------------------------------------------------------
    # 1. Input handling & keep a copy of the raw counts
    # --------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # keep float for later arithmetic
    if X_raw.ndim != 2:
        raise ValueError("Input X must be two‑dimensional (cells × genes)")
    n_cells, n_genes = X_raw.shape

    # --------------------------------------------------------------
    # 2. Variance‑stabilising transform (square‑root) & library‑size normalisation
    # --------------------------------------------------------------
    # square‑root transform: y = sqrt(x)
    X_work = np.sqrt(X_raw)
    # normalise each cell to have unit summed expression (libsize = original sums)
    X_work, libsize = scprep.normalize.library_size_normalize(
        X_work, rescale=1.0, return_library_size=True
    )   # libsize is (n_cells, 1)

    # --------------------------------------------------------------
    # 3. Build the k‑NN graph (graphtools) – it computes a diffusion operator
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Graph automatically does PCA reduction if n_pca < n_genes
    graph = graphtools.Graph(
        X_work,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # typically a sparse row‑stochastic matrix (cells × cells)

    # --------------------------------------------------------------
    # 4. Choose data representation according to solver
    # --------------------------------------------------------------
    if solver == "approximate":
        # low‑dimensional embedding + fast inverse followed by diffusion
        data = graph.data_nu          # shape (cells, n_components)
    elif solver == "exact":
        # use the original (normalised sqrt) data directly
        data = X_work
    else:
        raise ValueError("solver must be either 'exact' or 'approximate'")

    # --------------------------------------------------------------
    # 5. Diffusion – always use the iterative sparse multiplication path
    # --------------------------------------------------------------
    if t > 0:
        if verbose:
            print("[magic_denoise] Diffusing for t = {} steps".format(t))
        for _ in range(t):
            # diff_op is row‑stochastic → it preserves non‑negativity
            if sp.issparse(diff_op):
                data = diff_op.dot(data)
            else:
                data = np.dot(diff_op, data)
    else:
        # t == 0 -> no diffusion (just return transformed data)
        pass

    # --------------------------------------------------------------
    # 6. If we used the approximate representation, map back to the original space
    # --------------------------------------------------------------
    if solver == "approximate":
        # inverse_transform brings the low‑dim representation back to the original
        # (normalised sqrt) dimensionality.
        data = graph.inverse_transform(data, columns=None)

    # --------------------------------------------------------------
    # 7. Inverse variance‑stabilising transform & rescale to original library sizes
    # --------------------------------------------------------------
    # data currently holds sqrt‑normalised values → square to revert sqrt
    data_imputed = np.square(data)

    # multiply by the original library size (broadcast over genes)
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )   # shape (cells, genes)

    # clip negative values that can appear due to numerical noise
    np.maximum(data_imputed, 0.0, out=data_imputed)

    # --------------------------------------------------------------
    # 8. Blend original non‑zero counts with the imputed values
    # --------------------------------------------------------------
    if not (0.0 <= retain_original_weight <= 1.0):
        raise ValueError("retain_original_weight must be between 0 and 1")
    if retain_original_weight > 0:
        # original entries that are strictly > 0
        mask_nonzero = X_raw > 0
        # weighted average: alpha * raw + (1‑alpha) * imputed
        data_imputed[mask_nonzero] = (
            retain_original_weight * X_raw[mask_nonzero]
            + (1.0 - retain_original_weight) * data_imputed[mask_nonzero]
        )

    # --------------------------------------------------------------
    # 9. Final sanity checks & runtime budget enforcement
    # --------------------------------------------------------------
    elapsed = time.time() - start
    if elapsed > budget_s:
        raise RuntimeError(
            f"magic_denoise exceeded time budget ({elapsed:.1f}s > {budget_s}s)."
        )
    if verbose:
        print(f"[magic_denoise] Finished in {elapsed:.2f}s – sum={data_imputed.sum():.2f}")

    return data_imputed
