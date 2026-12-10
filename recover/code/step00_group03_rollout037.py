def magic_denoise(
    X,
    knn=5,
    t=3,
    n_pca=100,
    solver="approximate",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    eps=0.0,
    verbose=False,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion
    while using the *reversed* normalisation order (diffuse first,
    normalise afterwards).  The function returns a dense array with the
    same shape as the input.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, default 5
        Number of nearest neighbours for the graph.
    t : int, default 3
        Diffusion time (number of diffusion steps, integer power of the
        diffusion operator).
    n_pca : int, default 100
        Number of PCs used by graphtools (set to ``None`` when n_genes
        ≤ n_pca).
    solver : {"approximate", "exact"}, default "approximate"
        Use the Nyström (approximate) formulation (fast for >~1 k cells)
        or the exact diffusion matrix.
    decay : float, default 1
        Gaussian kernel decay (1 = standard Gaussian, <1 sharpens the
        kernel).
    knn_max : int or None, default None
        Upper bound for the number of neighbours examined (default
        ``knn * 3``).
    random_state : int or None
        Random seed for the graph construction.
    n_jobs : int, default 1
        Number of CPU cores for the graph building.
    eps : float, default 0.0
        Values smaller than ``eps`` are set to zero after diffusion.
        Useful to remove tiny background artefacts.
    verbose : bool, default False
        Print a few diagnostic messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (non‑negative, float64).
    """
    import numpy as np
    import scipy.sparse as sp
    import graphtools
    import scprep

    # ------------------------------------------------------------------
    # 1. Prepare data – keep raw counts, only apply a variance stabilising
    #    square‑root transform.  No library‑size scaling at this stage.
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)          # (cells, genes)
    if verbose:
        print("[magic_denoise] raw matrix shape:", X_arr.shape)

    # Store original per‑cell library sizes (row sums) for later rescaling.
    libsize = X_arr.sum(axis=1, keepdims=True)                 # (cells, 1)

    # Square‑root transform – variance stabilising for Poisson data.
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2. Build the diffusion graph on the sqrt‑transformed counts.
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    n_pcs = n_pca if X_sqrt.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_sqrt,
        n_pca=n_pcs,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    if verbose:
        print("[magic_denoise] built graph – n_cells:", graph.n_obs,
              "n_pcs used:", graph.n_components)

    # ------------------------------------------------------------------
    # 3. Choose representation for diffusion.
    #    *approximate* uses the Nyström low‑rank representation
    #    (graph.data_nu) which is fast and memory‑efficient.
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_rep = graph.data_nu               # (cells, n_components)
    else:
        # exact mode – use the (possibly sparse) transformed data
        data_rep = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op                     # diffusion operator (cells × cells)

    # ------------------------------------------------------------------
    # 4. Diffuse for ``t`` steps.
    #    For small graphs we can form the dense power, otherwise we
    #    multiply iteratively (works for both dense and sparse ops).
    # ------------------------------------------------------------------
    if t > 0:
        if sp.issparse(diff_op) or diff_op.shape[0] > 2000:
            # iterative multiplication (sparse or large dense)
            diffused = data_rep.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
        else:
            # dense operator – use matrix_power (fast for small n)
            diff_mat = diff_op.toarray() if sp.issparse(diff_op) else diff_op
            diff_mat_t = np.linalg.matrix_power(diff_mat, t)
            diffused = diff_mat_t.dot(data_rep)
    else:
        diffused = data_rep

    # ------------------------------------------------------------------
    # 5. Map back to gene space (only needed for the Nyström approx.).
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)
    else:
        diffused = scprep.utils.toarray(diffused)

    # ------------------------------------------------------------------
    # 6. Undo the square‑root (square) and optionally zero‑out tiny values.
    # ------------------------------------------------------------------
    denoised = np.square(diffused)

    if eps > 0.0:
        denoised[denoised < eps] = 0.0

    # ------------------------------------------------------------------
    # 7. Restore original library sizes per cell.
    #    After diffusion the total counts per cell change; we rescale
    #    each cell so that its sum equals the original sum.
    # ------------------------------------------------------------------
    current_libsize = denoised.sum(axis=1, keepdims=True)      # (cells, 1)

    # Avoid division by zero – if a cell got completely zeroed we keep it zero.
    with np.errstate(divide="ignore", invalid="ignore"):
        scale_factors = np.where(
            current_libsize > 0,
            libsize / current_libsize,
            0.0,
        )
    denoised = denoised * scale_factors

    # ------------------------------------------------------------------
    # 8. Final sanity checks – non‑negative and same shape as input.
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – final sum:", denoised.sum())
        print("[magic_denoise] shape check:", denoised.shape == X_arr.shape)

    return denoised
