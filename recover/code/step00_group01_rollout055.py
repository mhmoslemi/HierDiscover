def magic_denoise(X, **kwargs):
    """
    Denoise raw scRNA‑seq count matrices with a diffusion‑based approach
    (inspired by MAGIC) and a few carefully‑chosen refinements.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    **kwargs : dict, optional
        Parameters controlling the graph and diffusion.  Recognised keys are:

        - knn (int, default 10) : number of nearest neighbours.
        - t (int, default 3) : diffusion time (number of applications of the
          Markov operator).
        - n_pca (int, default 30) : PCA dimensionality for graph construction.
        - solver (str, ``'approximate'`` or ``'exact'``) : Nystrom approximation
          for the diffusion operator.
        - decay (float, default 1) : exponential decay of the affinity kernel.
        - knn_max (int or None, default ``knn*3``) : maximum neighbourhood size.
        - random_state (int or RandomState, optional) : reproducibility.
        - n_jobs (int, default 1) : parallel workers for graph construction.
        - mixing (float in [0,1], default 0.3) : linear interpolation between the
          original normalised data and the diffused data (0 → no diffusion,
          1 → full diffusion).
        - threshold (float ≥0, default 0.5) : after inverse‑transform, values
          smaller than this are set to zero (helps Poisson NLL).
        - transform (str, ``'sqrt'`` or ``'log'``) : variance‑stabilising
          transform applied before graph construction.
        - verbose (bool, default False) : print progress information.
        - any other keys are ignored.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix in the original (raw) scale.
    """
    # --------------------------------------------------------------------- #
    # 1️⃣  Parse hyper‑parameters                                            #
    # --------------------------------------------------------------------- #
    import numpy as np
    import scprep
    import graphtools

    knn        = kwargs.get('knn', 10)
    t          = kwargs.get('t', 3)
    n_pca      = kwargs.get('n_pca', 30)
    solver     = kwargs.get('solver', 'approximate')
    decay      = kwargs.get('decay', 1)
    knn_max    = kwargs.get('knn_max', None)
    random_state = kwargs.get('random_state', None)
    n_jobs     = kwargs.get('n_jobs', 1)
    mixing     = kwargs.get('mixing', 0.3)          # 0 = no diffusion, 1 = full diffusion
    threshold  = kwargs.get('threshold', 0.5)       # absolute count threshold after inverse‑transform
    transform  = kwargs.get('transform', 'sqrt')    # ``'sqrt'`` or ``'log'``
    verbose    = kwargs.get('verbose', False)

    if knn_max is None:
        knn_max = knn * 3

    # --------------------------------------------------------------------- #
    # 2️⃣  Convert to dense float64                                            #
    # --------------------------------------------------------------------- #
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # --------------------------------------------------------------------- #
    # 3️⃣  Variance‑stabilising transform                                   #
    # --------------------------------------------------------------------- #
    if transform == 'sqrt':
        X_trans = np.sqrt(X_arr)
    elif transform == 'log':
        X_trans = np.log1p(X_arr)
    else:
        raise ValueError("transform must be either 'sqrt' or 'log'")

    # --------------------------------------------------------------------- #
    # 4️⃣  Library‑size normalisation (rows sum to 1)                        #
    # --------------------------------------------------------------------- #
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1, return_library_size=True
    )   # libsize has shape (n_cells,)

    # --------------------------------------------------------------------- #
    # 5️⃣  Build the k‑NN / diffusion graph                                 #
    # --------------------------------------------------------------------- #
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
    diff_op = graph.diff_op                     # sparse Markov matrix (n_cells × n_cells)

    # --------------------------------------------------------------------- #
    # 6️⃣  Data matrix to be diffused                                        #
    # --------------------------------------------------------------------- #
    if solver == "approximate":
        data_mat = graph.data_nu
    else:
        data_mat = scprep.utils.to_array_or_spmatrix(graph.data)

    data_imputed = scprep.utils.toarray(data_mat)   # dense (n_cells × n_genes)

    # --------------------------------------------------------------------- #
    # 7️⃣  Diffusion (t applications of the Markov operator)               #
    # --------------------------------------------------------------------- #
    if t > 0:
        if verbose:
            print("[magic_denoise] Diffusing for t =", t)
        for _ in range(t):
            # diff_op is sparse; dot with a dense matrix is fast and memory‑efficient
            data_imputed = diff_op.dot(data_imputed)

    # --------------------------------------------------------------------- #
    # 8️⃣  Linear mixing of original & diffused data (optional)             #
    # --------------------------------------------------------------------- #
    if mixing is not None and mixing != 0:
        mix = float(mixing)
        if not 0.0 <= mix <= 1.0:
            raise ValueError("mixing must be within [0, 1]")
        if verbose:
            print("[magic_denoise] Mixing original & diffused data (mix = {:.2f})".format(mix))
        data_imputed = (1.0 - mix) * X_norm + mix * data_imputed

    # --------------------------------------------------------------------- #
    # 9️⃣  Inverse variance‑stabilising transform                            #
    # --------------------------------------------------------------------- #
    if transform == 'sqrt':
        data_imputed = np.square(data_imputed)
    else:   # 'log'
        data_imputed = np.expm1(data_imputed)

    # --------------------------------------------------------------------- #
    # 10️⃣  Restore the original library sizes                               #
    # --------------------------------------------------------------------- #
    data_imputed = data_imputed * libsize[:, None]   # broadcast multiplication

    # --------------------------------------------------------------------- #
    # 11️⃣  Post‑processing – push tiny values to zero (helps Poisson NLL)   #
    # --------------------------------------------------------------------- #
    if threshold is not None and threshold > 0:
        if verbose:
            print("[magic_denoise] Thresholding values < {:.2f} to zero".format(threshold))
        data_imputed[data_imputed < threshold] = 0.0

    # --------------------------------------------------------------------- #
    # 12️⃣  Numerical safety – no negative entries                           #
    # --------------------------------------------------------------------- #
    np.maximum(data_imputed, 0, out=data_imputed)

    return data_imputed
