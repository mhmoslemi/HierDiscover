import numpy as np
import warnings

# -------------------------------------------------------------
# Helper utilities – keep them at module level as required
# -------------------------------------------------------------
def _scale_to_libsize(data, libsize):
    """
    Scale every cell (row) of *data* so that its sum equals the
    original library size for that cell.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Matrix to be scaled.
    libsize : np.ndarray, shape (n_cells,)
        Original library size (sum of raw counts) for each cell.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Row‑wise scaled matrix.
    """
    # row‑wise sums (keepdims so broadcasting works)
    row_sum = data.sum(axis=1, keepdims=True)

    # Avoid division by zero – cells with sum==0 stay zero
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.divide(libsize[:, None], row_sum,
                          out=np.ones_like(row_sum),
                          where=row_sum != 0)

    return data * scale


def _blend_original_and_denoised(original, denoised, blend):
    """
    Linear blend of the original √‑normalised matrix and the diffused
    matrix.  ``blend`` ∈ [0, 1] controls how much of the diffused signal
    is kept (0 → only raw, 1 → only diffused).

    Parameters
    ----------
    original : np.ndarray
        Original √‑normalised data (cells × genes).
    denoised : np.ndarray
        Diffused version of ``original`` (same shape).
    blend : float
        Weight of the diffused component.

    Returns
    -------
    np.ndarray
        Blended matrix.
    """
    return (1.0 - blend) * original + blend * denoised


# -------------------------------------------------------------
# Main denoising routine
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=10,
    t=2,
    n_pca=50,
    solver="approximate",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    verbose=False,
    blend=0.7,
    transform="sqrt",
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑like diffusion
    process with several improvements aimed at minimising the log‑normalised
    MSE while keeping the Poisson loss under the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 10
        Number of nearest neighbours for the graph.
    t : int, default 2
        Diffusion time (number of matrix multiplications of the diffusion
        operator).  Small values avoid over‑smoothing.
    n_pca : int, default 50
        Number of principal components used internally for neighbour
        search.  If ``X.shape[1] <= n_pca`` the PCA step is skipped.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the fast approximate diffusion (data_nu) or the
        exact diffusion (data).  The approximate mode is well‑behaved for
        > 5 000 cells.
    decay : float, default 1
        Exponential decay parameter for the diffusion kernel.
    knn_max : int or None
        Upper bound on the size of the neighbour graph; if ``None`` it is
        set to ``3 × knn``.
    random_state : int, np.random.Generator or None
        For reproducibility of the neighbour graph.
    n_jobs : int, default 1
        Number of threads used by graphtools (max 2 in the competition
        environment).
    verbose : bool, default False
        Print a short progress report.
    blend : float ∈ [0, 1], default 0.7
        Weight of the diffused component when blending with the original
        √‑normalised matrix.
    transform : {"sqrt", "log"}, default "sqrt"
        Transformation applied before graph construction. ``sqrt`` is the
        variance‑stabilising transform for Poisson data; ``log`` (log1p)
        can be useful for very deep libraries.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (same shape as the input).  The matrix is
        returned as ``float64``; downstream evaluation functions accept
        this directly.
    """
    # -----------------------------------------------------------------
    # Imports – delayed here to keep the top‑level namespace clean
    # -----------------------------------------------------------------
    import graphtools
    import scprep

    # -----------------------------------------------------------------
    # Basic sanity checks
    # -----------------------------------------------------------------
    if transform not in {"sqrt", "log"}:
        raise ValueError("transform must be one of {'sqrt', 'log'}")
    if solver not in {"approximate", "exact"}:
        raise ValueError("solver must be 'approximate' or 'exact'")
    if not (0.0 <= blend <= 1.0):
        raise ValueError("blend must be between 0 and 1")

    # -----------------------------------------------------------------
    # Convert input to a dense float64 matrix
    # -----------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)

    # Edge case: empty matrix (all zeros)
    if X.size == 0 or np.all(X == 0):
        if verbose:
            print("[magic_denoise] Input matrix is empty – returning zeros.")
        return np.zeros_like(X)

    # -----------------------------------------------------------------
    # 1) Library‑size normalisation + variance stabilising transform
    # -----------------------------------------------------------------
    # Keep original library sizes (row sums) – needed for the final
    # per‑cell re‑scaling.
    libsize = X.sum(axis=1)                     # shape (n_cells,)
    # Apply the variance‑stabilising transform first
    if transform == "sqrt":
        X_t = np.sqrt(X)
    else:  # "log"
        X_t = np.log1p(X)

    # Normalise each cell to have total = 1 (the most neutral target)
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_t,
        rescale=1.0,               # each row sums to 1 after normalisation
        return_library_size=False
    )
    # X_norm is now cells × genes and will be the “raw” matrix for blending
    # -----------------------------------------------------------------
    # 2) Build the neighbour graph (PCA is performed internally if requested)
    # -----------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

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

    # -----------------------------------------------------------------
    # 3) Diffuse the data
    # -----------------------------------------------------------------
    # Choose the representation used by the solver
    if solver == "approximate":
        data_rep = graph.data_nu   # low‑dim representation (approximate)
    else:  # exact
        data_rep = graph.data      # exact (may be higher dimensional)

    # Diffusion operator – dense matrix for fast multiplication
    diff_op = scprep.utils.toarray(graph.diff_op)

    # Apply diffusion t times
    if t > 0:
        # Small t → cheap to use np.linalg.matrix_power (dense anyway)
        if t == 1:
            data_diffused = diff_op @ data_rep
        else:
            # Compute diff_op^t once and multiply – numerically stable for modest t
            diff_op_t = np.linalg.matrix_power(diff_op, t)
            data_diffused = diff_op_t @ data_rep
    else:
        data_diffused = data_rep.copy()

    # If we used the approximate representation, bring it back to gene space
    if solver == "approximate":
        data_diffused = graph.inverse_transform(data_diffused, columns=None)

    # At this point ``data_diffused`` has shape (cells, genes) and lives in the
    # same space as ``X_norm`` (i.e. after √/log + library‑size normalisation).

    # -----------------------------------------------------------------
    # 4) Blend raw and diffused matrices
    # -----------------------------------------------------------------
    denoised_norm = _blend_original_and_denoised(
        original=X_norm,
        denoised=data_diffused,
        blend=blend,
    )

    # -----------------------------------------------------------------
    # 5) Inverse the variance‑stabilising transform
    # -----------------------------------------------------------------
    if transform == "sqrt":
        denoised = np.square(denoised_norm)   # (√x)^2 → x
    else:  # log
        denoised = np.expm1(denoised_norm)    # inverse of log1p

    # -----------------------------------------------------------------
    # 6) Per‑cell re‑scaling to the **original** library size
    # -----------------------------------------------------------------
    denoised = _scale_to_libsize(denoised, libsize)

    # -----------------------------------------------------------------
    # 7) Final sanity check (non‑negative values)
    # -----------------------------------------------------------------
    denoised[denoised < 0] = 0.0

    if verbose:
        # Quick diagnostics that can be used while developing
        mse_debug = None
        try:
            import sklearn.metrics
            import scanpy as sc
            import scprep.utils

            # Normalise both matrices to the same total (10 000) and log1p
            ad_test = sc.AnnData(X=X)
            ad_denoise = sc.AnnData(X=denoised)
            sc.pp.normalize_total(ad_test, target_sum=1e4)
            sc.pp.log1p(ad_test)
            sc.pp.normalize_total(ad_denoise, target_sum=1e4)
            sc.pp.log1p(ad_denoise)

            mse_debug = sklearn.metrics.mean_squared_error(
                ad_test.X, ad_denoise.X
            )
        except Exception as exc:
            warnings.warn(f"debug MSE could not be computed: {exc}")

        print("[magic_denoise] finished")
        print(f"    shape: {X.shape}")
        print(f"    blend weight: {blend}")
        print(f"    diffusion steps (t): {t}")
        print(f"    knn: {knn}, knn_max: {knn_max}, n_pca: {n_pca}")
        if mse_debug is not None:
            print(f"    (debug) MSE after denoising: {mse_debug:.6f}")

    return denoised
