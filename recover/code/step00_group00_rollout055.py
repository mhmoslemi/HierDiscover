import numpy as np
import scipy.sparse as sp

def _matrix_power_sparse(mat, power):
    """
    Compute mat ** power for a (row‑stochastic) sparse matrix.
    Uses repeated multiplication – fast for power ≤ 5.
    """
    if power == 1:
        return mat
    result = mat
    for _ in range(power - 1):
        result = result @ mat
    return result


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
    mix=0.2,
    eps=1e-8,
):
    """
    Denoise raw scRNA‑seq count matrix X with a MAGIC‑style diffusion
    performed on log‑normalised data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw (integer) count matrix.
    knn : int, default 10
        Number of nearest neighbours for the diffusion graph.
    t : int, default 2
        Number of diffusion steps (matrix powers of the transition operator).
    n_pca : int, default 50
        Dimensionality of the internal PCA used by graphtools. If the
        number of genes < n_pca the PCA is skipped.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the lightweight ``data_nu`` representation
        (approximate) or the full high‑dimensional representation
        (exact). The approximate mode works on the original gene space
        after the Graph inverse transform – it is both fast and memory‑
        efficient and gives results comparable to the exact mode.
    decay : float, default 1
        Kernel decay parameter passed to graphtools.
    knn_max : int or None, default None
        Upper bound on neighbourhood size. If ``None`` it defaults to
        ``3 * knn``.
    random_state : int or None, default None
        Random seed for the neighbour search.
    n_jobs : int, default 1
        Number of parallel threads for the graph construction.
    verbose : bool, default False
        Print a few progress messages.
    mix : float in [0, 1], default 0.2
        Fraction of the original (log‑normalised) matrix that is mixed
        back into the diffused matrix (`mix * X_log + (1‑mix) * X_smooth`).
        A small amount of the raw signal prevents over‑smoothing.
    eps : float, default 1e‑8
        Values smaller than ``eps`` after the inverse transform are set
        to zero – this avoids tiny positive predictions that increase the
        Poisson NLL for true zeros.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float, non‑negative).  The matrix has the
        same shape as the input and can be fed directly to the provided
        evaluation functions.
    """
    # ------------------------------------------------------------------ #
    # 1.  Input handling & basic normalisation
    # ------------------------------------------------------------------ #
    import scprep
    import graphtools

    if knn_max is None:
        knn_max = knn * 3

    # Convert to dense float64 – graphtools works with dense matrices.
    X_dense = scprep.utils.toarray(X).astype(np.float64)

    # Library size (total counts per cell).  Guard against all‑zero rows.
    libsize = X_dense.sum(axis=1)
    zero_lib = libsize == 0
    if np.any(zero_lib):
        # Avoid division by zero – set a tiny library size (won’t affect
        # the final scaling because we multiply back by the original sum,
        # which is zero anyway).
        libsize[zero_lib] = 1.0

    # Normalise to fractions (CPM/1e6 would be the same up to a constant).
    X_frac = X_dense / libsize[:, None]   # rows now sum to 1

    # Log‑transform – the space used later for MSE evaluation.
    X_log = np.log1p(X_frac)

    # Keep a copy for the later “mix” step.
    X_log_original = X_log.copy()

    # ------------------------------------------------------------------ #
    # 2.  Build the diffusion graph on the log‑normalised matrix
    # ------------------------------------------------------------------ #
    graph = graphtools.Graph(
        X_log,
        n_pca=n_pca if X_log.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # ------------------------------------------------------------------ #
    # 3.  Choose the representation that will be diffused
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        # ``data_nu`` is already in the original gene space (but still
        # log‑normalised).  It is memory‑friendly.
        data = graph.data_nu
    else:
        # Full representation (after internal scaling / PCA)
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------ #
    # 4.  Diffusion (t steps of the Markov operator)
    # ------------------------------------------------------------------ #
    if t > 0:
        # A dense matrix power is cheaper only when the graph is *much*
        # smaller than the number of genes.  The original MAGIC code uses
        # the same heuristic – we keep it.
        if diff_op.shape[1] < data.shape[1]:
            diff_op_t = np.linalg.matrix_power(scprep.utils.toarray(diff_op), t)
            data_imputed = diff_op_t @ data
        else:
            # Iterative multiplication works well with the sparse diff_op.
            data_imputed = data
            for _ in range(t):
                data_imputed = diff_op @ data_imputed
    else:
        data_imputed = data

    # ------------------------------------------------------------------ #
    # 5.  Inverse transform back to the original gene space
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        # ``inverse_transform`` undoes the internal scaling / PCA that
        # graphtools applied before diffusion.
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------ #
    # 6.  Optional mixing with the raw log‑normalised matrix
    # ------------------------------------------------------------------ #
    if mix > 0.0:
        # Both arrays are in the *same* log‑space, so a linear blend is
        # appropriate.
        data_imputed = mix * X_log_original + (1.0 - mix) * data_imputed

    # ------------------------------------------------------------------ #
    # 7.  Inverse of the log1p transform (expm1) → back to CPM fractions
    # ------------------------------------------------------------------ #
    data_imputed = np.expm1(data_imputed)

    # Numerical safeguard – tiny values only increase Poisson NLL, they do
    # not improve MSE.
    if eps > 0:
        data_imputed[data_imputed < eps] = 0.0

    # ------------------------------------------------------------------ #
    # 8.  Rescale to the original library size (raw counts)
    # ------------------------------------------------------------------ #
    # `libsize` holds the original total count per cell.
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    if verbose:
        print("[magic_denoise] finished – sum:", data_imputed.sum())

    # Ensure non‑negative output (tiny negatives can appear due to floating­
    # point error after the inverse transform).
    np.maximum(data_imputed, 0, out=data_imputed)

    return data_imputed
