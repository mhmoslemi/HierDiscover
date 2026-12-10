import numpy as np
import graphtools
import scprep


def _scale_rows_to_target(mat, target_sums):
    """
    Scale each row of ``mat`` so that its sum equals the corresponding entry
    in ``target_sums`` (both 2‑D arrays with shape (n_cells, 1)).
    """
    # current row sums, avoid division by zero
    row_sums = mat.sum(axis=1, keepdims=True)
    # replace zeros by 1 to keep the scaling factor safe
    row_sums[row_sums == 0] = 1.0
    scale = target_sums / row_sums
    return mat * scale


def magic_denoise(
    X,
    knn=5,
    t=2,
    n_pca=100,
    solver="approximate",            # kept for API compatibility – not used
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    verbose=False,
    blend_alpha=0.1,                 # 0 → pure diffusion, 1 → raw counts
    transform="sqrt",                # \"sqrt\" or \"log1p\"
):
    """
    Denoise a raw scRNA‑seq count matrix using diffusion on the *raw*
    (or log‑transformed) data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose
        Parameters forwarded to :class:`graphtools.Graph`.  They control the
        neighbourhood size, diffusion time, dimensionality reduction for the
        graph, kernel decay, etc.
    blend_alpha : float, default 0.1
        Weight of the original counts in the final linear blend
        (``0`` → only diffused signal, ``1`` → no denoising).
    transform : {\"sqrt\", \"log1p\"}, default \"sqrt\"
        Variance‑stabilising transform applied **before** graph construction.
        ``\"sqrt\"`` reproduces the classic MAGIC setting,
        ``\"log1p\"`` often gives a smaller MSE because the evaluation also
        uses a log‑transform.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float, not integer).  The matrix has the same
        shape as the input and can be fed directly to the provided
        ``evaluate_mse`` / ``evaluate_poisson`` functions.
    """
    # ----------------------------------------------------------------------
    # 1.  Basic preparation -------------------------------------------------
    # ----------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)      # dense float copy
    n_cells, n_genes = X_arr.shape

    # original library sizes – will be used to restore the correct scale
    libsize = X_arr.sum(axis=1, keepdims=True)              # (n_cells, 1)
    # safeguard against empty cells
    libsize[libsize == 0] = 1.0

    # ----------------------------------------------------------------------
    # 2.  Variance‑stabilising transform (no library‑size normalisation) --
    # ----------------------------------------------------------------------
    if transform == "sqrt":
        X_work = np.sqrt(X_arr)
    elif transform == "log1p":
        X_work = np.log1p(X_arr)
    else:
        raise ValueError("transform must be 'sqrt' or 'log1p'")

    # ----------------------------------------------------------------------
    # 3.  Build the diffusion graph ----------------------------------------
    # ----------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print("[magic_denoise] building graph (knn=%d, knn_max=%d, n_pca=%s)" %
              (knn, knn_max, None if n_pca is None else n_pca))

    graph = graphtools.Graph(
        X_work,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                                 # sparse (n_cells,n_cells)

    # ----------------------------------------------------------------------
    # 4.  Diffusion ---------------------------------------------------------
    # ----------------------------------------------------------------------
    # start from the transformed data (no library‑size normalisation)
    data = X_work

    if t <= 0:
        data_imputed = data.copy()
    else:
        # iterative multiplication keeps the operator sparse
        data_imputed = data.copy()
        for i in range(t):
            data_imputed = diff_op.dot(data_imputed)

    # ----------------------------------------------------------------------
    # 5.  Optional linear blend with the original signal --------------------
    # ----------------------------------------------------------------------
    if blend_alpha > 0.0:
        # after diffusion we are still in the transformed space
        data_imputed = (1.0 - blend_alpha) * data_imputed + blend_alpha * X_work

    # ----------------------------------------------------------------------
    # 6.  Inverse transform -------------------------------------------------
    # ----------------------------------------------------------------------
    if transform == "sqrt":
        denoised_counts = np.square(data_imputed)           # back to count‑scale
    else:  # log1p
        denoised_counts = np.expm1(data_imputed)

    # ----------------------------------------------------------------------
    # 7.  Re‑scale each cell to its original library size -----------------
    # ----------------------------------------------------------------------
    denoised_counts = _scale_rows_to_target(denoised_counts, libsize)

    # Clip any tiny negative values that may appear due to numerical noise
    if np.any(denoised_counts < 0):
        denoised_counts = np.clip(denoised_counts, 0, None)

    if verbose:
        # Quick sanity check – totals should match the original library sizes
        total_diff = np.abs(denoised_counts.sum(axis=1) - libsize.ravel()).mean()
        print("[magic_denoise] mean library‑size deviation after rescaling: %.6f"
              % total_diff)

    return denoised_counts
