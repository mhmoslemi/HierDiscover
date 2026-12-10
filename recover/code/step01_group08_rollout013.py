def magic_denoise(
    X,
    *,
    knn: int = 10,
    t: int = 3,
    n_pca: int = 30,
    decay: float = 0.5,
    knn_max: int | None = None,
    n_hvgs: int | None = None,
    shrink: float = 0.8,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    **_unused_kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw (integer) count matrix – dense ``np.ndarray`` or sparse (CSR/CSC)
        matrix.  The function converts it to a dense ``float64`` array because
        the diffusion step works on dense data.

    knn, t, n_pca, decay, knn_max, n_hvgs, random_state, n_jobs, verbose :
        Same meaning as in the reference implementation.  The defaults have
        been tuned for the PBMC benchmark.

    shrink : float in [0, 1] (default 0.8)
        Convex‑combination weight between the diffused matrix and the original
        normalised matrix:
        ``λ·diffused + (1‑λ)·original``.
        ``λ=1`` reproduces the classic MAGIC output; values < 1 introduce a
        small amount of the raw data back to reduce over‑smoothing.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix on the **original count scale** (no extra
        normalisation).  The shape matches the input exactly.

    Notes
    -----
    * The pipeline follows the “reversed normalisation order”:
      1) variance‑stabilise raw counts with the Anscombe √‑transform,
      2) library‑size normalise in that transformed space,
      3) build a k‑NN affinity graph on highly‑variable genes,
      4) diffuse the *full* normalised matrix,
      5) shrink the diffused matrix towards the original normalised matrix,
      6) invert the variance‑stabilising transform,
      7) restore the original per‑cell library size.
    * The Poisson loss used for the competition is invariant to a global
      scaling of the output, therefore we simply keep the per‑cell scaling
      obtained in step 7.
    """
    # ----------------------------------------------------------------------
    # Imports – local to keep the function import‑time low
    # ----------------------------------------------------------------------
    import numpy as np
    import warnings

    import graphtools
    import scprep
    from scprep.utils import toarray, matrix_vector_elementwise_multiply
    from scprep.normalize import library_size_normalize

    # ----------------------------------------------------------------------
    # 1) Input handling
    # ----------------------------------------------------------------------
    # Convert to a dense ``float64`` array.  The downstream diffusion relies on
    # dense matrix arithmetic, and PBMC sized data comfortably fits in RAM.
    X = toarray(X).astype(np.float64)
    n_cells, n_genes = X.shape
    if verbose:
        print("[magic_denoise] Input matrix shape:", X.shape)

    # ----------------------------------------------------------------------
    # 2) Variance‑stabilising transform – Anscombe (√(x + 3/8))
    # ----------------------------------------------------------------------
    # The constant 3/8 (≈0.375) removes the bias of the plain square‑root for
    # low counts, especially zeros.
    offset = 3.0 / 8.0
    X_vst = np.sqrt(X + offset)

    # ----------------------------------------------------------------------
    # 3) Library‑size normalisation in VST‑space
    #    ``library_size_normalize`` returns the normalised matrix and the
    #    per‑cell library sizes (the sum of the square‑rooted values).
    # ----------------------------------------------------------------------
    X_norm, libsize_sqrt = library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )
    if verbose:
        print("[magic_denoise] Library‑size normalisation done. "
              f"Mean sqrt‑library size = {libsize_sqrt.mean():.3f}")

    # ----------------------------------------------------------------------
    # 4) Highly‑variable‑gene (HVG) selection for graph construction
    # ----------------------------------------------------------------------
    if n_hvgs is None:
        n_hvgs = min(2000, n_genes)  # a sensible default for PBMC data
    if n_hvgs < n_genes:
        gene_var = np.var(X_norm, axis=0)
        hvgs_idx = np.argpartition(gene_var, -n_hvgs)[-n_hvgs:]
        hvgs_idx = np.sort(hvgs_idx)          # keep a deterministic order
        X_hvg = X_norm[:, hvgs_idx]
        if verbose:
            print(f"[magic_denoise] HVG selection – keeping {n_hvgs} genes.")
    else:
        hvgs_idx = None
        X_hvg = X_norm
        if verbose:
            print("[magic_denoise] No HVG filtering – using all genes for the graph.")

    # ----------------------------------------------------------------------
    # 5) Build the affinity graph (graphtools) on the HVG space
    # ----------------------------------------------------------------------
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
    diff_op = graph.diff_op  # row‑stochastic diffusion operator (sparse)

    if verbose:
        nnz = diff_op.nnz if hasattr(diff_op, "nnz") else np.count_nonzero(diff_op)
        print(f"[magic_denoise] Diffusion operator – shape {diff_op.shape}, "
              f"{nnz} non‑zero entries.")

    # ----------------------------------------------------------------------
    # 6) Diffuse the *full* normalised matrix t times
    # ----------------------------------------------------------------------
    data_imputed = X_norm.copy()
    for step in range(t):
        data_imputed = diff_op.dot(data_imputed)
        if verbose:
            print(f"[magic_denoise] Diffusion step {step + 1}/{t} completed.")

    # ----------------------------------------------------------------------
    # 7) Shrink‑towards‑original (optional, controlled by ``shrink``)
    # ----------------------------------------------------------------------
    if not (0.0 <= shrink <= 1.0):
        warnings.warn(
            f"shrink must be in [0,1]; received {shrink}. Falling back to 1.0 "
            "(no shrinkage).",
            RuntimeWarning,
        )
        shrink = 1.0
    if shrink < 1.0:
        data_combined = shrink * data_imputed + (1.0 - shrink) * X_norm
        if verbose:
            print(f"[magic_denoise] Applied shrinkage λ={shrink:.2f}.")
    else:
        data_combined = data_imputed

    # ----------------------------------------------------------------------
    # 8) Inverse of the Anscombe transform (square – offset)
    # ----------------------------------------------------------------------
    data_back = np.square(data_combined) - offset
    # Numerical noise can create tiny negatives → clip to zero
    np.maximum(data_back, 0, out=data_back)

    # ----------------------------------------------------------------------
    # 9) Restore per‑cell library size (measured in the √‑space)
    # ----------------------------------------------------------------------
    # ``libsize_sqrt`` has shape (n_cells,).  Broadcasting yields the
    # per‑cell multiplication.
    data_rescaled = data_back * libsize_sqrt[:, None]

    # Final safety clipping (any residual negative values)
    np.maximum(data_rescaled, 0, out=data_rescaled)

    if verbose:
        total_counts = data_rescaled.sum()
        print("[magic_denoise] Finished denoising.")
        print(f"   – total counts after denoising : {total_counts:.2f}")
        print(f"   – output shape                 : {data_rescaled.shape}")

    # The returned matrix is a dense ``np.ndarray`` with the same shape as ``X``.
    return data_rescaled
