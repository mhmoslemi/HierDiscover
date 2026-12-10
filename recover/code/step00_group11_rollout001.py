import numpy as np
import graphtools
import scprep
import scipy.sparse as sp

def _row_scale(matrix, scaling):
    """Multiply each row of a dense matrix by the corresponding value in `scaling`."""
    # ``scaling`` is 1‑D, shape (n_cells,)
    return matrix * scaling[:, np.newaxis]


def magic_denoise(
    X,
    knn=5,
    t=3,
    n_pca=100,
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    verbose=False,
    transform="sqrt",      # "sqrt" (default) or "log"
    threshold=0.0,         # values smaller than this are set to 0 after rescaling
    solver="full",         # kept for backward compatibility – ignored
):
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based approach
    (a light‑weight re‑implementation of MAGIC with *reversed* normalisation).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose :
        See the original MAGIC implementation – they control the graph construction
        and the diffusion process.
    transform : {{'sqrt', 'log'}}, default='sqrt'
        Variance‑stabilising transform applied **before** diffusion.
        ``'sqrt'``   –  √x   (Anscombe transform for Poisson);
        ``'log'``    –  log1p(x).
    threshold : float, default=0.0
        After the diffusion and re‑scaling, all entries < ``threshold`` are set to zero.
        This helps the Poisson‑NLL without noticeably affecting the log‑MSE.
    solver : str, default='full'
        Kept for API compatibility – the current implementation always works on the
        full data (no “approximate” branch).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) expression matrix.
    """
    # ----------------------------------------------------------------------
    # 1.  Basic checks / conversion
    # ----------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)  # dense, float64

    if knn_max is None:
        knn_max = knn * 3

    # ----------------------------------------------------------------------
    # 2.  Variance‑stabilising transform (no library‑size normalisation yet)
    # ----------------------------------------------------------------------
    if transform == "sqrt":
        X_work = np.sqrt(X)
    elif transform == "log":
        X_work = np.log1p(X)
    else:
        raise ValueError("transform must be 'sqrt' or 'log'")

    # ----------------------------------------------------------------------
    # 3.  Build diffusion graph on the transformed data
    # ----------------------------------------------------------------------
    graph = graphtools.Graph(
        X_work,
        n_pca=n_pca if X_work.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op           # shape (n_cells, n_cells), usually sparse
    data = X_work                     # initialise data to be diffused

    # ----------------------------------------------------------------------
    # 4.  Diffusion (t steps)
    # ----------------------------------------------------------------------
    if t > 0:
        # When the operator is small we can afford a dense power; otherwise iterate.
        if diff_op.shape[0] < data.shape[1]:  # same heuristic as the original code
            diff_dense = scprep.utils.toarray(diff_op)
            diff_t = np.linalg.matrix_power(diff_dense, t)
            data = diff_t.dot(data)
            if verbose:
                print("[magic_denoise] diffusion performed via matrix_power")
        else:
            # use the (possibly sparse) operator repeatedly
            for i in range(t):
                data = diff_op.dot(data)
            if verbose:
                print(f"[magic_denoise] diffusion performed via {t} iterations")

    # ----------------------------------------------------------------------
    # 5.  Inverse the variance‑stabilising transform
    # ----------------------------------------------------------------------
    if transform == "sqrt":
        data = np.square(data)               # (sqrt → original scale)
    else:  # log
        data = np.expm1(data)                # inverse of log1p

    # ----------------------------------------------------------------------
    # 6.  Rescale each cell back to its original library size
    # ----------------------------------------------------------------------
    libsize_orig = X.sum(axis=1)            # original total counts per cell
    row_sums = data.sum(axis=1)

    # avoid division by zero (cells that were completely empty stay empty)
    scale = np.zeros_like(libsize_orig)
    nonzero = row_sums != 0
    scale[nonzero] = libsize_orig[nonzero] / row_sums[nonzero]

    data = _row_scale(data, scale)

    # ----------------------------------------------------------------------
    # 7.  Optional post‑diffusion thresholding (helps Poisson loss)
    # ----------------------------------------------------------------------
    if threshold > 0.0:
        data[data < threshold] = 0.0

    # Ensure non‑negative output (tiny negative numbers can appear because of
    # floating‑point round‑off).
    np.maximum(data, 0, out=data)

    if verbose:
        print("[magic_denoise] finished – sum:", data.sum())

    return data
