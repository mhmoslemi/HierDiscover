import numpy as np
import graphtools
import scprep
import warnings


def _sqrt_transform(X):
    """Variance stabilising sqrt transform (used by default)."""
    return np.sqrt(X)


def _log1p_transform(X):
    """Alternative VST – kept for completeness."""
    return np.log1p(X)


def magic_denoise(
    X,
    *,
    knn=30,
    t=2,
    n_pca=50,
    solver="approximate",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.85,
    transform="sqrt",
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with reversed normalisation order.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 30
        Number of nearest neighbours used to build the affinity graph.
    t : int, default 2
        Number of diffusion steps (matrix power of the transition operator).
    n_pca : int, default 50
        Number of principal components kept inside the graph (None → no PCA).
    solver : {{'approximate', 'exact'}}, default 'approximate'
        Whether to use the low‑rank approximation (`graph.data_nu`) or the
        full‑rank data stored in the graph.
    decay : float, default 1
        Decay parameter for the kernel (as used by graphtools).
    knn_max : int or None, default None
        Upper bound on the number of neighbours considered by graphtools.
        If None it is set to ``knn * 3``.
    random_state : int or None, default None
        Seed for the random components of the graph construction.
    n_jobs : int, default 2
        Number of threads used by graphtools (subject to the global limit of 2).
    blend : float in [0, 1], default 0.85
        Weight given to the diffused signal.  ``1`` corresponds to the
        original MAGIC implementation; smaller values keep a fraction of the
        original (library‑size‑normalised) matrix and often lower the MSE.
    transform : {{'sqrt', 'log1p', 'none'}}, default 'sqrt'
        Variance‑stabilising transform applied before normalisation.
    verbose : bool, default False
        If True, prints a few diagnostic messages.
    **kwargs
        Additional unused keyword arguments (kept for API compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The output follows the exact same
        scaling as the reference implementation so that the provided
        evaluation functions can be used without modification.
    """
    # ----------------------------------------------------------------------
    # 1.  Input handling & VST
    # ----------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)

    if transform == "sqrt":
        X_work = _sqrt_transform(X)
    elif transform == "log1p":
        X_work = _log1p_transform(X)
    elif transform == "none":
        X_work = X.copy()
    else:
        raise ValueError("transform must be one of 'sqrt', 'log1p', 'none'")

    # ----------------------------------------------------------------------
    # 2.  Library‑size normalisation in the transformed space
    # ----------------------------------------------------------------------
    # scprep returns (X_norm, libsize) where each row of X_norm sums to 1.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_work, rescale=1, return_library_size=True
    )
    # Guard against cells with zero library size (all‑zero rows)
    zero_lib = libsize == 0
    if np.any(zero_lib):
        # In practice this should be rare – just keep the rows zero.
        libsize[zero_lib] = 1.0

    # Keep a copy for later blending
    X_original_norm = X_norm.copy()

    # ----------------------------------------------------------------------
    # 3.  Build the diffusion graph
    # ----------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print("[magic_denoise] Building graph …")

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

    diff_op = graph.diff_op          # sparse transition matrix
    if solver == "approximate":
        # low‑rank approximation (fast)
        data = graph.data_nu
    else:
        # exact data (uses full‑rank matrix)
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ----------------------------------------------------------------------
    # 4.  Diffusion (t steps) – keep everything sparse
    # ----------------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] Diffusing for t={t} steps …")
    for _ in range(t):
        # `diff_op` is sparse, `data` is dense → result stays dense
        data = diff_op.dot(data)

    # ----------------------------------------------------------------------
    # 5.  (Optional) Inverse PCA transform – only needed for the approximate solver
    # ----------------------------------------------------------------------
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    # ----------------------------------------------------------------------
    # 6.  Blend diffused signal with the original normalised matrix
    # ----------------------------------------------------------------------
    blend = float(blend)
    if not (0.0 <= blend <= 1.0):
        raise ValueError("blend must be in the interval [0, 1]")
    if blend < 1.0:
        data = blend * data + (1.0 - blend) * X_original_norm

    # ----------------------------------------------------------------------
    # 7.  Reverse the VST and re‑scale by the original (sqrt) library size
    # ----------------------------------------------------------------------
    if transform == "sqrt":
        data = np.square(data)                 # (sqrt_norm)^2
    elif transform == "log1p":
        data = np.expm1(data)                  # inverse of log1p
    # else: 'none' → nothing to invert

    # Multiply by the stored library size (the sum of sqrt‑counts per cell)
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize, axis=0
    )

    # Ensure cells that originally had zero library size stay zero
    if np.any(zero_lib):
        denoised[zero_lib, :] = 0.0

    if verbose:
        print(f"[magic_denoise] Finished – output sum: {denoised.sum():.6f}")

    return denoised
