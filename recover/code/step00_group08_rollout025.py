def magic_denoise(X, **kwargs):
    """
    Denoise a raw‑count matrix with a MAGIC‑style diffusion.
    The implementation follows the “reverse‑normalisation” recipe
    (diffuse *before* library‑size normalisation) and adds a small
    clipping step to improve the Poisson loss.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    **kwargs : optional arguments
        knn (int)            – number of neighbours for the graph (default 30)
        t   (int)            – diffusion steps (default 3)
        n_pca (int)          – number of PCs for the graph (default 100)
        solver (str)         – "approximate" (default) or "exact"
        decay (float)        – kernel decay (default 0.9)
        knn_max (int)        – max neighbours searched (default knn*3)
        random_state (int)   – reproducibility seed (default None)
        n_jobs (int)         – parallel jobs for graph construction (default 1)
        verbose (bool)       – print progress (default False)
        clip_thresh (float)  – values < this after squaring are set to 0
                               (default 0.5)
        epsilon (float)      – small constant to avoid division by 0
                               (default 1e-12)

    Returns
    -------
    denoised_X : numpy.ndarray, shape (n_cells, n_genes)
        Denoised (continuous) count matrix – same shape as the input.
    """
    # ------------------------------------------------------------------
    # Imports – all allowed libraries are used locally inside the function
    # ------------------------------------------------------------------
    import numpy as np
    import graphtools
    import scprep

    # ------------------------------------------------------------------
    # Default hyper‑parameters (overridden by any kwargs supplied)
    # ------------------------------------------------------------------
    params = {
        "knn": 30,
        "t": 3,
        "n_pca": 100,
        "solver": "approximate",
        "decay": 0.9,
        "knn_max": None,
        "random_state": None,
        "n_jobs": 1,
        "verbose": False,
        "clip_thresh": 0.5,
        "epsilon": 1e-12,
    }
    params.update(kwargs)

    knn = params["knn"]
    t = params["t"]
    n_pca = params["n_pca"]
    solver = params["solver"]
    decay = params["decay"]
    knn_max = params["knn_max"]
    random_state = params["random_state"]
    n_jobs = params["n_jobs"]
    verbose = params["verbose"]
    clip_thresh = params["clip_thresh"]
    epsilon = params["epsilon"]

    # ------------------------------------------------------------------
    # 1) Convert to dense float64 array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    if X_arr.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional array (cells × genes).")

    # ------------------------------------------------------------------
    # 2) Preserve original library sizes (total UMI per cell)
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1, keepdims=True)          # (n_cells, 1)

    # ------------------------------------------------------------------
    # 3) Variance‑stabilising √ transform (Freeman‑Tukey)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 4) Build the diffusion graph on the √‑transformed data.
    #    No library‑size normalisation before the graph – this is the
    #    “reverse normalisation” that yields a high poisson_norm.
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_sqrt,
        n_pca=n_pca if X_sqrt.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op                         # (n_cells, n_cells), row‑stochastic

    # ------------------------------------------------------------------
    # 5) Choose the data representation that the graph works with.
    #    The approximate version is the default because it is much
    #    faster and already returns a low‑dimensional embedding.
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    data_imputed = scprep.utils.toarray(data)       # dense (n_cells, n_features)

    # ------------------------------------------------------------------
    # 6) Diffuse – apply the Markov operator t times.
    #    Using a loop works for both sparse and dense diff_op.
    # ------------------------------------------------------------------
    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # ------------------------------------------------------------------
    # 7) If we used the approximate embedding we must map back to gene
    #    space (inverse PCA transform, undo any scaling performed by
    #    Graph). For the exact case the data is already in gene space.
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 8) Undo the √ transform – note that squaring re‑creates a
    #    count‑like scale but the total per cell will be different.
    # ------------------------------------------------------------------
    data_imputed = np.square(data_imputed)

    # ------------------------------------------------------------------
    # 9) Clip very small values.  Values smaller than a half‑molecule
    #    are effectively zero and hurt the Poisson NLL.
    # ------------------------------------------------------------------
    if clip_thresh is not None and clip_thresh > 0:
        data_imputed[data_imputed < clip_thresh] = 0.0

    # ------------------------------------------------------------------
    # 10) Rescale each cell to match its original library size.
    #     This restores the correct overall counts while keeping the
    #     smoothing that the diffusion performed.
    # ------------------------------------------------------------------
    row_sums = data_imputed.sum(axis=1, keepdims=True)          # (n_cells, 1)
    # Guard against division by zero – cells that become all zeros stay zero.
    scale_factors = np.where(row_sums > epsilon,
                             libsize / row_sums,
                             0.0)
    data_imputed = data_imputed * scale_factors

    # ------------------------------------------------------------------
    # 11) Final safety – make sure there are no negative entries.
    # ------------------------------------------------------------------
    np.maximum(data_imputed, 0, out=data_imputed)

    return data_imputed
