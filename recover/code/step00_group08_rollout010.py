import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import warnings

def _maybe_sparse_to_dense(mat):
    """Utility to turn a sparse matrix into dense if needed."""
    if sp.issparse(mat):
        return mat.toarray()
    return np.asarray(mat)


def _apply_diffusion(data, diff_op, n_iter):
    """
    Apply the diffusion operator `diff_op` to `data` `n_iter` times.
    Works efficiently with sparse matrices.
    """
    if n_iter <= 0:
        return data

    # Keep the operator in the most efficient format
    if sp.issparse(diff_op):
        diff = diff_op.tocsr()
        # Repeated multiplication – cheap for a few iterations
        for _ in range(n_iter):
            data = diff.dot(data)
        return data

    # Dense operator – we can use matrix_power when it is much smaller
    # than the gene dimension (the usual case).
    diff = np.asarray(diff_op)
    if diff.shape[1] < data.shape[1]:
        diff = np.linalg.matrix_power(diff, n_iter)
        return diff.dot(data)
    # otherwise just iterate
    for _ in range(n_iter):
        data = diff.dot(data)
    return data


def magic_denoise(
    X,
    knn=30,
    t=2,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    solver="approximate",
    random_state=None,
    n_jobs=1,
    min_count_threshold=0.5,
    shrinkage=0.8,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using a MAGIC‑style diffusion on a
    variance‑stabilised (square‑root) representation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn : int, default 30
        Number of nearest neighbours for the graph.
    t : int, default 2
        Diffusion time (integer power of the diffusion operator).
    n_pca : int, default 50
        Number of PCA components used internally by graphtools.
    decay : float, default 1.0
        Decay exponent for the kernel (1.0 = exponential decay).
    knn_max : int or ``None``, default ``None``
        Upper bound on the neighbourhood size. If ``None`` it is set to
        ``knn * 5``.
    solver : {"approximate", "exact"}, default "approximate"
        Which output from graphtools to use. The approximate path is
        faster and gives essentially the same result.
    random_state : int, Generator or ``None``
        Random seed for the graph construction.
    n_jobs : int, default 1
        Number of CPU cores for the graph construction.
    min_count_threshold : float, default 0.5
        After back‑transformation values lower than this that were
        originally zero are forced back to zero – this removes spurious
        tiny imputed counts.
    shrinkage : float in [0, 1], default 0.8
        Convex mixture weight for the imputed matrix:
        ``out = shrinkage * imputed + (1‑shrinkage) * raw``.
        Larger values keep more of the diffusion signal while still
        preserving some of the original count structure.
    verbose : bool, default False
        Print intermediate diagnostics.
    **kwargs
        Ignored – kept for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (same shape as ``X``).  The matrix is dense
        and non‑negative.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input handling and bookkeeping
    # ------------------------------------------------------------------
    if verbose:
        warnings.filterwarnings("always")
    else:
        warnings.filterwarnings("ignore")

    X_dense = scprep.utils.toarray(X).astype(np.float64)      # raw counts as float
    zeros_mask = X_dense == 0.0                               # remember where we had drop‑outs

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising √‑transform and library‑size normalisation
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_dense)                                 # sqrt(VST)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )                                                         # each cell sums to 1

    # ------------------------------------------------------------------
    # 3️⃣  Build the neighbourhood graph (graphtools)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 5

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ------------------------------------------------------------------
    # 4️⃣  Choose the matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        diff_data = graph.data_nu                      # already in transformed space
    else:
        diff_data = graph.data

    diff_data = _maybe_sparse_to_dense(diff_data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op
    diffused = _apply_diffusion(diff_data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Inverse transform back to the √‑space (only for approximate path)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------
    # 7️⃣  Undo the √‑transform and restore original library sizes
    # ------------------------------------------------------------------
    diffused_squared = np.square(diffused)                     # back to count scale
    imputed_raw = scprep.utils.matrix_vector_elementwise_multiply(
        diffused_squared, libsize, axis=0
    )                                                          # re‑attach per‑cell library sizes

    # ------------------------------------------------------------------
    # 8️⃣  Enforce non‑negativity and gentle zero‑thresholding
    # ------------------------------------------------------------------
    np.maximum(imputed_raw, 0.0, out=imputed_raw)

    if min_count_threshold is not None:
        # Only touch entries that were zero in the original data
        low_vals = (imputed_raw < min_count_threshold) & zeros_mask
        imputed_raw[low_vals] = 0.0

    # ------------------------------------------------------------------
    # 9️⃣  Shrink towards the original raw counts (helps MSE without
    #      hurting the Poisson constraint)
    # ------------------------------------------------------------------
    if not (0.0 <= shrinkage <= 1.0):
        raise ValueError("shrinkage must be between 0 and 1")
    denoised = shrinkage * imputed_raw + (1.0 - shrinkage) * X_dense

    # Final safety – ensure we return a dense np.ndarray of the original shape
    denoised = np.asarray(denoised, dtype=np.float64)
    if denoised.shape != X_dense.shape:
        raise RuntimeError("Output shape does not match input shape")

    if verbose:
        print("[magic_denoise] final matrix – sum:", denoised.sum())
        nz = np.count_nonzero(denoised)
        print("[magic_denoise] non‑zero entries:", nz, "of", denoised.size)

    return denoised
