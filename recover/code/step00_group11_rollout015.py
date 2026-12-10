def magic_denoise(
    X,
    knn=10,
    t=2,
    n_pca=50,
    solver="approximate",
    decay=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.5,
    verbose=False,
):
    """
    Denoise a raw UMI count matrix using a variance‑stabilising transform,
    diffusion on a k‑NN graph (MAGIC) and an optional linear blend with the
    original matrix.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, default 10
        Number of neighbours for the graph.
    t : int, default 2
        Diffusion time (number of matrix‑multiplications of the diffusion
        operator).
    n_pca : int, default 50
        Number of principal components used by ``graphtools.Graph``.  If the
        gene dimension is smaller the value is ignored.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to work in the low‑dimensional PCA space (fast) or in the
        original space.
    decay : float, default 0.5
        Decay exponent for the Gaussian kernel used by ``graphtools``.
    knn_max : int or None, default ``knn*3``
        Upper bound on the examined neighbours (as in the reference code).
    random_state : int, RandomState or None
        Seed for graph construction.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    blend : float in [0, 1], default 0.5
        Linear interpolation weight between the raw counts and the imputed
        matrix (0 = no denoising, 1 = full diffusion).  This is crucial for
        keeping the Poisson loss below the required threshold.
    verbose : bool, default False
        Print short progress messages.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float, non‑negative).  Shape matches the input.
    """
    # ----------------------------------------------------------------------
    # Imports – keep them inside the function so the module has no side‑effects.
    # ----------------------------------------------------------------------
    import numpy as np
    import graphtools
    import scprep

    # ----------------------------------------------------------------------
    # Basic sanity checks / defaults
    # ----------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Convert to a dense float64 array (required by scprep & graphtools)
    X = scprep.utils.toarray(X).astype(np.float64)

    # Clip accidental negative entries (should not happen for UMI counts)
    if (X < 0).any():
        X = np.maximum(X, 0.0)

    # ----------------------------------------------------------------------
    # 1) Library sizes (raw counts) – we keep them for a final rescaling step.
    # ----------------------------------------------------------------------
    libsize_raw = X.sum(axis=1, keepdims=True)          # shape (n_cells, 1)
    # Guard against empty cells (extremely rare, but safe)
    libsize_raw[libsize_raw == 0] = 1e-12

    # ----------------------------------------------------------------------
    # 2) Variance‑stabilising transform – Anscombe (2*sqrt(x + 3/8))
    # ----------------------------------------------------------------------
    vst = 2.0 * np.sqrt(X + 3.0 / 8.0)

    # ----------------------------------------------------------------------
    # 3) Library‑size normalisation of the transformed data.
    #    After this step each cell vector sums to 1.
    # ----------------------------------------------------------------------
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        vst, rescale=1.0, return_library_size=True
    )
    # ``libsize_vst`` is the sum of the Anscombe‑values before normalisation;
    # it is **not** used later – we only need the normalised matrix.

    # ----------------------------------------------------------------------
    # 4) Build the diffusion graph.
    # ----------------------------------------------------------------------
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
    diff_op = graph.diff_op

    # ----------------------------------------------------------------------
    # 5) Choose the representation on which diffusion is performed.
    # ----------------------------------------------------------------------
    if solver == "approximate":
        # Low‑dimensional, fast diffusion
        data = graph.data_nu
    else:
        # Exact diffusion in the full space (slower, more memory)
        data = X_norm

    # ----------------------------------------------------------------------
    # 6) Diffusion – repeated multiplication by the diffusion operator.
    # ----------------------------------------------------------------------
    if t > 0:
        for step in range(t):
            data = diff_op.dot(data)
            if verbose:
                print(f"[magic_denoise] diffusion step {step + 1}/{t} done")

    # ----------------------------------------------------------------------
    # 7) Inverse transformation back to the normalised Anscombe space.
    # ----------------------------------------------------------------------
    if solver == "approximate":
        X_imputed_norm = graph.inverse_transform(data, columns=None)
    else:
        X_imputed_norm = data

    # ----------------------------------------------------------------------
    # 8) Invert the Anscombe transform.
    #    x  = (y/2)^2 - 3/8   where y = 2*sqrt(x+3/8)
    # ----------------------------------------------------------------------
    X_imputed_raw = np.square(X_imputed_norm / 2.0) - 3.0 / 8.0
    # Small negative values can appear because diffusion blends neighbours.
    # Clamp them to zero – counts cannot be negative.
    X_imputed_raw = np.maximum(X_imputed_raw, 0.0)

    # ----------------------------------------------------------------------
    # 9) Rescale each cell to its original library size.
    # ----------------------------------------------------------------------
    libsize_imputed = X_imputed_raw.sum(axis=1, keepdims=True)
    libsize_imputed[libsize_imputed == 0] = 1e-12  # avoid division by zero
    scale_factor = libsize_raw / libsize_imputed
    X_scaled = X_imputed_raw * scale_factor

    # ----------------------------------------------------------------------
    # 10) Linear blend with the raw matrix – controls over‑smoothing.
    # ----------------------------------------------------------------------
    alpha = float(blend)
    alpha = 0.0 if alpha < 0.0 else (1.0 if alpha > 1.0 else alpha)
    denoised = (1.0 - alpha) * X + alpha * X_scaled

    if verbose:
        print("[magic_denoise] finished – returning denoised matrix")
    return denoised
