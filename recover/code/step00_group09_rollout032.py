# ------------------------------------------------------------
#  Improved MAGIC‑style denoising with reversed normalisation
# ------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scanpy as sc  # only to satisfy import‑time dependencies


def _diffuse(diff_op, data, t, verbose=False):
    """
    Apply the diffusion operator `diff_op` to `data` for `t` steps.
    If the operator is small we use a dense matrix‑power, otherwise we
    perform repeated sparse multiplication to keep memory low.
    """
    if t == 0:
        return data

    # Try to stay sparse – many Graphs return a csr_matrix
    if sp.issparse(diff_op):
        cur = data
        for i in range(t):
            cur = diff_op.dot(cur)
        return cur
    else:
        # dense diff_op – use matrix_power only for very small t
        if t <= 3:
            diff_op_dense = np.asarray(diff_op)
            diff_op_t = np.linalg.matrix_power(diff_op_dense, t)
            return diff_op_t.dot(data)
        else:
            cur = data
            for i in range(t):
                cur = diff_op.dot(cur)
            return cur


def magic_denoise(
    X,
    knn=5,
    t=3,
    n_pca=100,
    solver="approximate",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    verbose=False,
):
    """
    Denoise a raw UMI count matrix with a MAGIC‑like diffusion.
    The implementation follows the “reverse normalisation’’ recipe that
    maximises the Poisson‑likelihood on the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, optional (default 5)
        Number of nearest neighbours for the graph.
    t : int, optional (default 3)
        Diffusion time (power of the diffusion operator).
    n_pca : int, optional (default 100)
        Number of PCA components for the internal dimensionality reduction.
    solver : {{'approximate', 'exact'}}, optional (default 'approximate')
        Whether to work with the Nystrom‑approximation (fast) or the exact
        transformed data.
    decay : float, optional (default 1)
        Exponential decay for the kernel.
    knn_max : int or None, optional
        Upper bound on the number of neighbours considered during the
        construction of the sparse graph.  If ``None`` it defaults to ``3*knn``.
    random_state : int or None, optional
        Seed for reproducible graph construction.
    n_jobs : int, optional (default 1)
        Number of threads used by the underlying graph construction.
    verbose : bool, optional (default False)
        If True, prints a few diagnostics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float, non‑negative).  The shape matches the
        input ``X``.
    """
    # ------------------------------------------------------------------
    # 1. Input handling & book‑keeping
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)      # (cells, genes)

    # original library sizes – needed only for the final rescaling step
    libsize = X.sum(axis=1)
    # Guard against completely empty cells (should not happen in real data)
    libsize = np.where(libsize == 0, 1.0, libsize)

    # ------------------------------------------------------------------
    # 2. Variance stabilising transformation (square‑root)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X)            # still (cells, genes)

    # ------------------------------------------------------------------
    # 3. Build the diffusion graph on the raw √‑counts
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_sqrt,
        n_pca=n_pca if X_sqrt.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op                     # (cells, cells), stochastic
    if solver == "approximate":
        data = graph.data_nu                    # data already transformed (√‑counts)
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    if verbose:
        print("[magic_denoise] data shape:", data.shape, "sum:", data.sum())
        print("[magic_denoise] diff_op non‑zero fraction:",
              np.mean(diff_op != 0))

    # ------------------------------------------------------------------
    # 4. Diffusion
    # ------------------------------------------------------------------
    data_imputed = _diffuse(diff_op, data, t, verbose=verbose)

    if verbose:
        print("[magic_denoise] after diffusion sum:", data_imputed.sum())

    # If we used the Nystrom approximation we need to map the result back
    # to the original gene space.
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)
        if verbose:
            print("[magic_denoise] after inverse_transform sum:",
                  data_imputed.sum())

    # ------------------------------------------------------------------
    # 5. Inverse VST  (√ → counts)
    # ------------------------------------------------------------------
    data_imputed = np.square(data_imputed)   # back to count‑scale (still float)

    # ------------------------------------------------------------------
    # 6. Re‑scale each cell to its original library size.
    #    This is the *only* place where we use the library size,
    #    i.e. we “denoise first, normalise later”.
    # ------------------------------------------------------------------
    row_sums = data_imputed.sum(axis=1)
    # avoid division by zero (unlikely after diffusion)
    row_sums = np.where(row_sums == 0, 1.0, row_sums)
    scaling = libsize / row_sums                     # (cells,)
    denoised = data_imputed * scaling[:, None]       # broadcast

    # Numerical safety – negative values can appear only due to rounding
    denoised = np.clip(denoised, 0, None)

    if verbose:
        print("[magic_denoise] final denoised sum:", denoised.sum())

    return denoised
