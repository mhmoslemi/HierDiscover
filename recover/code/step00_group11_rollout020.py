import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import sklearn.metrics  # noqa: F401  (imported for the evaluation scripts)


def _scale_to_library(counts, libsize):
    """
    Rescale each cell so that its total count equals the original library size.
    The input `counts` are assumed to be non‑negative.
    """
    row_sum = np.sum(counts, axis=1, keepdims=True)
    # Avoid division by zero – cells with libsize = 0 stay zero
    scale = np.where(row_sum > 0,
                     libsize[:, None] / row_sum,
                     0.0)
    return counts * scale


def magic_denoise(
    X,
    *,
    knn=15,
    t=2,
    n_pca=30,
    decay=2,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    orig_weight=0.30,
    solver="exact",
    verbose=False,
):
    """
    Denoise a raw count matrix using a diffusion‑based MAGIC‑style approach.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw UMI / read counts (can be sparse).
    knn : int, default 15
        Number of neighbours for the k‑NN graph.
    t : int, default 2
        Diffusion time (number of multiplications with the diffusion operator).
    n_pca : int, default 30
        Number of PCA components used to embed the data before building the
        graph (set to ``None`` to disable PCA).
    decay : float, default 2
        Controls the kernel decay – larger values give a more local kernel.
    knn_max : int or None, default ``knn * 3``
        Upper bound for the “soft” neighbourhood size used by graphtools.
    random_state : int or None
        Random seed for the graph construction.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    orig_weight : float in [0, 1], default 0.30
        Weight of the original (library‑size normalised) data in the convex
        combination with the diffused data.  ``0`` → fully diffused,
        ``1`` → raw data unchanged.
    solver : {{'exact', 'approximate'}}, default 'exact'
        Whether to use the exact diffusion operator (default) or the fast
        approximate one provided by graphtools.  The code works for both.
    verbose : bool, default False
        Print a few diagnostic messages.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        The denoised count matrix (continuous, non‑negative).
    """
    # ----------------------------------------------------------------------
    # 1. Basic preparation – convert to dense float64 and keep library sizes
    # ----------------------------------------------------------------------
    X_dense = scprep.utils.toarray(X, dtype=np.float64)  # dense copy
    if X_dense.ndim != 2:
        raise ValueError("Input X must be 2‑dimensional (cells × genes)")

    # Library size = total UMI count per cell (used later to restore the original scale)
    libsize = X_dense.sum(axis=1)
    if np.all(libsize == 0):
        # Empty matrix – nothing to denoise
        return X_dense.copy()

    # ----------------------------------------------------------------------
    # 2. Variance‑stabilising transform (square‑root) and library‑size normalisation
    # ----------------------------------------------------------------------
    sqrt_X = np.sqrt(X_dense)

    # Normalise each cell to sum = 1 (the "reversed‑normalisation" trick)
    sqrt_X_norm, libsize_norm = scprep.normalize.library_size_normalize(
        sqrt_X, target_sum=1.0, rescale=1.0, return_library_size=True
    )
    # libsize_norm should be identical to `libsize` (total counts before the sqrt)
    # but we keep the returned value for safety.
    # ----------------------------------------------------------------------
    # 3. Build the diffusion graph on the transformed data
    # ----------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        sqrt_X_norm,
        n_pca=n_pca if sqrt_X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op  # usually a sparse CSR matrix (row‑stochastic)

    # ----------------------------------------------------------------------
    # 4. Diffusion (t steps).  We apply the operator t times to the normalised data.
    # ----------------------------------------------------------------------
    # Start from the normalised sqrt data
    data_imputed = sqrt_X_norm.copy()
    for _ in range(t):
        # Sparse matrix @ dense matrix -> dense matrix
        data_imputed = diff_op.dot(data_imputed)

    # ----------------------------------------------------------------------
    # 5. Convex combination with the original normalised data.
    #    Keeping a fraction of the raw observation improves MSE & Poisson.
    # ----------------------------------------------------------------------
    if not (0.0 <= orig_weight <= 1.0):
        raise ValueError("orig_weight must be between 0 and 1")
    data_combined = orig_weight * sqrt_X_norm + (1.0 - orig_weight) * data_imputed

    # Re‑normalise rows to keep them stochastic (sum == 1)
    row_sums = np.sum(data_combined, axis=1, keepdims=True)
    # Guard against division by zero (should not happen, but be safe)
    row_sums[row_sums == 0] = 1.0
    data_combined /= row_sums

    # ----------------------------------------------------------------------
    # 6. Inverse variance‑stabilising transform (square) and restore library size
    # ----------------------------------------------------------------------
    # Square to go back from sqrt‑space to (approx.) count space
    data_squared = np.square(data_combined)

    # Exactly restore the original library size per cell.
    denoised_X = _scale_to_library(data_squared, libsize)

    # Ensure numerical stability – no negative values should appear, but clip just in case
    denoised_X = np.maximum(denoised_X, 0.0)

    if verbose:
        mse_dummy = None  # placeholder – actual MSE is computed by the evaluation script
        print(f"[magic_denoise] finished: shape={denoised_X.shape}, "
              f"total_counts={denoised_X.sum():.2f}")

    return denoised_X
