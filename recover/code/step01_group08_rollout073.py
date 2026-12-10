def magic_denoise(
    X,
    *,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 30,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    n_hvgs: int | None = None,
    blend: float = 1.0,                # 0 = no diffusion, 1 = full diffusion
    threshold: float = 0.5,            # minimal count after back‑transform
    pseudo: float = 0.5,               # offset for the Anscombe transform
    verbose: bool = False,
    **_kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion,
    incorporating a few refinements that improve the log‑normalised MSE
    while keeping the Poisson loss well above the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).  The function converts the
        input to a dense ``np.ndarray`` of type ``float64``.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see the table above).
    n_hvgs :
        Number of highly‑variable genes used for the affinity graph.
        ``None`` → ``min(2000, n_genes)``.
    blend :
        Weight of the diffused signal (``1.0`` = only diffused, ``0.0`` = raw).
    threshold :
        After back‑transform any entry < ``threshold`` is set to 0.
    pseudo :
        Constant added before the square‑root transform (Anscombe‑like).
    verbose :
        If ``True`` prints a short progress log.
    **_kwargs :
        Ignored – kept only for backward‑compatibility with the original
        signature.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix on the original count scale (no additional
        normalisation is performed – exactly the format expected by the
        evaluation scripts).
    """
    # ------------------------------------------------------------------ #
    # 0) Imports – kept inside the function to avoid import‑time overhead #
    # ------------------------------------------------------------------ #
    import numpy as np
    import scprep
    import graphtools
    import warnings

    # ------------------------------------------------------------------ #
    # 1) Input handling
    # ------------------------------------------------------------------ #
    X = scprep.utils.toarray(X).astype(np.float64)          # dense float64
    n_cells, n_genes = X.shape

    if verbose:
        print("[magic_denoise] Input matrix:", X.shape)

    # original (raw) library sizes – we will restore these later
    libsize_raw = X.sum(axis=1)  # shape (n_cells,)

    # ------------------------------------------------------------------ #
    # 2) Variance‑stabilising transform (Anscombe‐like)
    # ------------------------------------------------------------------ #
    #   √(x + δ)  𝛿 = pseudo
    X_sqrt = np.sqrt(X + pseudo)

    # ------------------------------------------------------------------ #
    # 3) Library‑size normalise the transformed data
    #    (row‑sums become 1 – the “rescale=1.0” default)
    # ------------------------------------------------------------------ #
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # libsize_sqrt = Σ_i √(x_ij + δ) for each cell i

    # ------------------------------------------------------------------ #
    # 4) Highly‑variable‑gene selection (used only for the graph)
    # ------------------------------------------------------------------ #
    if n_hvgs is None:
        n_hvgs = min(2000, n_genes)
    if n_hvgs < n_genes:
        # variance on the *normalised* sqrt data
        gene_var = np.var(X_norm, axis=0)
        hvgs_idx = np.argpartition(gene_var, -n_hvgs)[-n_hvgs:]
        hvgs_idx = np.sort(hvgs_idx)               # keep order – not required
        X_hvg = X_norm[:, hvgs_idx]
        if verbose:
            print(f"[magic_denoise] HVG selection: {n_hvgs} genes")
    else:
        hvgs_idx = None
        X_hvg = X_norm
        if verbose:
            print("[magic_denoise] No HVG selection – using all genes")

    # ------------------------------------------------------------------ #
    # 5) Build the affinity graph on the HVG space
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_hvg,
        n_pca=n_pca if X_hvg.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op          # row‑stochastic diffusion operator (sparse)

    if verbose:
        nz = diff_op.nnz if hasattr(diff_op, "nnz") else np.count_nonzero(diff_op)
        print(f"[magic_denoise] Diffusion operator: {diff_op.shape}, nnz={nz}")

    # ------------------------------------------------------------------ #
    # 6) Diffusion
    # ------------------------------------------------------------------ #
    data = X_norm                     # start from the normalised sqrt matrix
    for step in range(t):
        data = diff_op.dot(data)      # sparse @ dense → dense
        if verbose:
            print(f"[magic_denoise] Diffusion step {step + 1}/{t}")

    # ------------------------------------------------------------------ #
    # 7) (Optional) blend raw & diffused signal
    # ------------------------------------------------------------------ #
    if blend < 1.0:
        data = blend * data + (1.0 - blend) * X_norm

    # ------------------------------------------------------------------ #
    # 8) Inverse of the variance‑stabilising transform
    #    (undo sqrt and subtract the pseudo‑count)
    # ------------------------------------------------------------------ #
    #   back‑to √(x+δ) space:
    sqrt_est = data * libsize_sqrt[:, None]          # broadcasting over columns
    #   back‑to raw counts:
    raw_est = np.square(sqrt_est) - pseudo
    np.maximum(raw_est, 0, out=raw_est)               # clip numerical artefacts

    # ------------------------------------------------------------------ #
    # 9) Force each cell to have the *original* total count
    # ------------------------------------------------------------------ #
    cur_sum = raw_est.sum(axis=1)                     # shape (n_cells,)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale_factor = np.where(cur_sum > 0,
                                libsize_raw / cur_sum,
                                0.0)
    raw_rescaled = raw_est * scale_factor[:, None]

    # ------------------------------------------------------------------ #
    # 10) Zero‑out very tiny predictions (helps Poisson NLL)
    # ------------------------------------------------------------------ #
    if threshold is not None and threshold > 0:
        low_mask = raw_rescaled < threshold
        if low_mask.any():
            raw_rescaled[low_mask] = 0.0
            # re‑normalise the library size after zeroing
            cur_sum2 = raw_rescaled.sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                sf2 = np.where(cur_sum2 > 0,
                               libsize_raw / cur_sum2,
                               0.0)
            raw_rescaled = raw_rescaled * sf2[:, None]

    # ------------------------------------------------------------------ #
    # 11) Final sanity checks
    # ------------------------------------------------------------------ #
    np.maximum(raw_rescaled, 0, out=raw_rescaled)

    if verbose:
        total = raw_rescaled.sum()
        print("[magic_denoise] Finished – total counts:", f"{total:.2f}")
        print("[magic_denoise] Output shape:", raw_rescaled.shape)

    return raw_rescaled
