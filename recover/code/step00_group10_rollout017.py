def magic_denoise(
    X,
    *,
    knn: int = 10,
    t: int = 3,
    n_pca: int = 50,
    n_hvg: int = 2000,
    min_mean: float = 0.01,
    shrinkage: float = 0.2,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    **_: dict,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with HVG‑based graph construction and a small shrinkage toward the raw
    data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose :
        Parameters forwarded to ``graphtools.Graph``.
    n_hvg : int, default 2000
        Number of highly‑variable genes used for building the neighbour graph.
    min_mean : float, default 0.01
        Minimum mean expression (after √‑transform & library‑size scaling) for a
        gene to be considered as a HVG candidate.
    shrinkage : float in [0, 1], default 0.2
        Weight of the diffused matrix in the final convex combination
        (final = (1‑α)·raw + α·diffused).  Small values keep many zeros,
        improving MSE while still benefiting from diffusion.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, ready for downstream evaluation.
    """
    # ----------------------------------------------------------------------
    # 1. Basic conversion & √‑transform
    # ----------------------------------------------------------------------
    import scprep  # local import to keep function self‑contained
    import graphtools
    import numpy as np

    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)

    # √‑transform – variance stabilising for Poisson data
    X_sqrt = np.sqrt(X_raw)

    # ----------------------------------------------------------------------
    # 2. Library‑size normalisation (reverse order!)
    # ----------------------------------------------------------------------
    # Normalise each cell to total = 1 (the actual scale does not matter,
    # because we will multiply back the original library sizes later)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )  # libsize has shape (n_cells,)

    # ----------------------------------------------------------------------
    # 3. Highly‑variable‑gene selection for graph construction
    # ----------------------------------------------------------------------
    hvgs = _select_hvgs(X_norm, n_hvg=n_hvg, min_mean=min_mean)

    if verbose:
        print(
            f"[magic_denoise] HVG selection: {len(hvgs)} genes "
            f"(out of {X_norm.shape[1]})"
        )

    # ----------------------------------------------------------------------
    # 4. Build the cell‑cell affinity graph on the HVG space
    # ----------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm[:, hvgs],
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )

    # ----------------------------------------------------------------------
    # 5. Diffuse the *full* (√‑ and library‑scaled) matrix using the learned
    #    diffusion operator.
    # ----------------------------------------------------------------------
    # graphtools handles the power‑t diffusion internally (efficient for both
    # dense and sparse diffusion operators).
    X_diffused = graph.diffuse_data(X_norm, t=t)          # still (cells, genes)
    X_diffused = scprep.utils.toarray(X_diffused)        # guarantee dense

    # ----------------------------------------------------------------------
    # 6. Invert the preprocessing steps
    # ----------------------------------------------------------------------
    # 6.1 Undo the √‑transform
    X_imputed = np.square(X_diffused)

    # 6.2 Undo the library‑size normalisation (multiply each cell by its
    #     original library size in the √‑domain, then square keeps the original
    #     scale)
    X_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        X_imputed, libsize, axis=0
    )

    # ----------------------------------------------------------------------
    # 7. Shrink‑toward‑original counts (convex combination)
    # ----------------------------------------------------------------------
    alpha = float(shrinkage)
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("shrinkage must be between 0 and 1")

    X_final = (1.0 - alpha) * X_raw + alpha * X_imputed

    # ----------------------------------------------------------------------
    # 8. Re‑scale to the original library‑size sum (helps the Poisson‑loss
    #    scaling step to stay stable)
    # ----------------------------------------------------------------------
    total_original = X_raw.sum()
    total_final = X_final.sum()
    if total_final > 0:
        X_final *= total_original / total_final

    # ----------------------------------------------------------------------
    # 9. Clip negative values (should not happen, but guard against round‑off)
    # ----------------------------------------------------------------------
    np.clip(X_final, 0, None, out=X_final)

    return X_final
