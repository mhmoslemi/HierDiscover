def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    solver=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.  Sparse matrices are supported.
    knn, t, n_pca, solver, decay, knn_max : optional
        Parameters that control the diffusion graph.  If omitted we use
        sensible data‑driven defaults (see the code).
    random_state : int or ``np.random.RandomState``, optional
        Random seed for the graph construction.
    n_jobs : int, default 1
        Number of CPU cores used by ``graphtools``.
    verbose : bool, default False
        Print some progress information.
    **kwargs
        Additional keyword arguments are ignored (kept for compatibility).

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (real‑valued) counts.  The array is dense and non‑negative.
    """
    # ------------------------------------------------------------------
    # Imports (kept inside the function so the file stays self‑contained)
    # ------------------------------------------------------------------
    import numpy as np
    import graphtools
    import scprep
    import scipy.sparse as sp

    # ------------------------------------------------------------------
    # Helper: fast log‑CPM MSE (identical to the public evaluate_mse but
    # avoids AnnData overhead).  Used only for internal model selection.
    # ------------------------------------------------------------------
    def _log_cpm_mse(a, b):
        """Mean‑squared error on log‑CPM normalised data."""
        # a, b – dense float arrays, shape (cells, genes)
        # protect against rows with sum 0
        eps = 1e-12
        a_sum = a.sum(axis=1, keepdims=True)
        b_sum = b.sum(axis=1, keepdims=True)
        a_sum[a_sum == 0] = eps
        b_sum[b_sum == 0] = eps
        a_cpm = a * (10000.0 / a_sum)
        b_cpm = b * (10000.0 / b_sum)
        a_log = np.log1p(a_cpm)
        b_log = np.log1p(b_cpm)
        return ((a_log - b_log) ** 2).mean()

    # ------------------------------------------------------------------
    # 1.  Basic shape checks and conversion to dense float64
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X.shape

    # ------------------------------------------------------------------
    # 2.  Default hyper‑parameters (user supplied values win)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(5, int(np.sqrt(n_cells)))
    if knn_max is None:
        knn_max = knn * 3
    if t is None:
        t = 2               # 2‑step diffusion works well for PBMC
    if decay is None:
        decay = 0.8
    if n_pca is None:
        # we never need more than around 50 dimensions; keep it modest
        n_pca = min(50, max(10, n_genes // 3))
    if solver is None:
        solver = "exact" if n_cells <= 3000 else "approximate"

    # ------------------------------------------------------------------
    # 3.  Pre‑processing: √‑transform + library‑size normalisation
    # ------------------------------------------------------------------
    eps = 1e-6
    X_sqrt = np.sqrt(X + eps)

    # library‑size normalise so that each cell sums to 1 (rescale=1)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # libsize is a 1‑D array (sum of sqrt‑counts per cell)
    libsize = libsize.reshape(-1, 1)  # shape (cells, 1) for broadcasting

    # ------------------------------------------------------------------
    # 4.  Small internal grid search (≤ 4 candidates) to pick the best
    #     diffusion parameters w.r.t. log‑CPM MSE.
    # ------------------------------------------------------------------
    # Candidate configurations – they only differ in a few key knobs.
    # The list is deliberately tiny to keep runtime low.
    candidate_params = [
        dict(knn=knn, t=t, n_pca=n_pca, decay=decay),                     # baseline
        dict(knn=knn + 5, t=t, n_pca=n_pca, decay=decay),               # a bit more neighbours
        dict(knn=knn, t=t + 1, n_pca=n_pca, decay=decay),               # one extra diffusion step
        dict(knn=knn, t=t, n_pca=max(10, n_pca // 2), decay=decay),     # more aggressive dimensionality reduction
    ]

    best_score = np.inf
    best_denoised = None
    best_cfg = None

    for cfg in candidate_params:
        # --------------------------------------------------------------
        # Graph construction
        # --------------------------------------------------------------
        graph = graphtools.Graph(
            X_norm,
            n_pca=cfg["n_pca"] if X_norm.shape[1] > cfg["n_pca"] else None,
            knn=cfg["knn"],
            knn_max=knn_max,
            decay=cfg["decay"],
            thresh=1e-4,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=0,
        )

        # --------------------------------------------------------------
        # Diffusion – use the appropriate data source (approx. vs exact)
        # --------------------------------------------------------------
        if solver == "approximate":
            data = graph.data_nu               # already row‑normalised
        else:
            # `graph.data` is the (potentially) dense, non‑normalised matrix
            data = scprep.utils.to_array_or_spmatrix(graph.data)

        data_imputed = scprep.utils.toarray(data)  # (cells, genes)

        # Diffusion operator (could be sparse or dense)
        diff_op = graph.diff_op

        # Apply diffusion `t` times.  If the operator is dense we can use
        # matrix_power which is slightly faster for t = 2 or 3.
        if sp.issparse(diff_op):
            for _ in range(cfg["t"]):
                data_imputed = diff_op.dot(data_imputed)
        else:
            if cfg["t"] > 1:
                diff_op_t = np.linalg.matrix_power(diff_op, cfg["t"])
                data_imputed = diff_op_t.dot(data_imputed)
            else:
                data_imputed = diff_op.dot(data_imputed)

        # --------------------------------------------------------------
        # Inverse transform (only required for the approximate path)
        # --------------------------------------------------------------
        if solver == "approximate":
            data_imputed = graph.inverse_transform(data_imputed, columns=None)

        # --------------------------------------------------------------
        # Undo √‑transform and restore the original library size
        # --------------------------------------------------------------
        data_imputed = np.square(data_imputed)               # back to count‑scale
        data_imputed = data_imputed * libsize                # restore original library sizes

        # --------------------------------------------------------------
        # Light post‑processing (sparsify & clip outliers)
        # --------------------------------------------------------------
        # Remove spurious sub‑unit values – they hurt Poisson loss.
        data_imputed[data_imputed < 0.5] = 0.0

        # Clip each gene at its 99.5 th percentile to limit extreme outliers.
        # (Performed column‑wise – cheap because the matrix is dense now.)
        gene_high = np.percentile(data_imputed, 99.5, axis=0)
        data_imputed = np.minimum(data_imputed, gene_high)

        # --------------------------------------------------------------
        # Internal evaluation – keep the best configuration
        # --------------------------------------------------------------
        cur_score = _log_cpm_mse(X, data_imputed)
        if verbose:
            print(
                f"[magic_denoise] cfg={cfg} → internal log‑CPM MSE={cur_score:.5f}"
            )
        if cur_score < best_score:
            best_score = cur_score
            best_denoised = data_imputed
            best_cfg = cfg

        # clean up large objects early (helpful for the tight memory budget)
        del graph, data, data_imputed, diff_op

    # ------------------------------------------------------------------
    # 5.  Return the denoised matrix from the best configuration
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] best config:", best_cfg)
        print("[magic_denoise] best internal log‑CPM MSE:", best_score)

    # Ensure non‑negative output and correct dtype
    best_denoised[best_denoised < 0] = 0.0
    return best_denoised.astype(np.float64)
