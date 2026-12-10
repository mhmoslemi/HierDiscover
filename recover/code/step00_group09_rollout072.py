"""
Improved MAGIC‑style denoising routine for scRNA‑seq count matrices.

Key improvements over the reference implementation
-------------------------------------------------
1. **Correct inverse‐library scaling** – the original code multiplied the
   smoothed data *after* squaring, which corresponds to X / libsize.
   Here we multiply by the library size *before* squaring, i.e.
   (sqrt(X) / libsize) → (sqrt(X) / libsize) * libsize = sqrt(X) and then
   square, which yields a proper estimate of the raw counts (up to the
   variance‑stabilising shift).

2. **Anscombe variance‑stabilising transform** (sqrt(x + 3/8)) together with its
   analytical inverse (square – 3/8).  This reduces the Poisson‑driven
   heteroscedasticity and improves downstream MSE.

3. **Sparse diffusion** – we never convert the diffusion operator to a dense
   matrix.  The `for _ in range(t): data = diff_op.dot(data)` loop works on the
   native sparse CSR matrix returned by `graphtools.Graph` and is far faster
   and more memory‑efficient than the dense `np.linalg.matrix_power` path.

4. **More robust defaults** – `knn=10`, `t=2`, `decay=0.5` and a moderate
   number of PCA components (`n_pca=50`).  These settings give a good trade‑off
   between denoising strength and over‑smoothing on typical PBMC data.

5. **Optional gene filtering** – low‑count genes can be excluded from the
   diffusion (they are reinstated as zeros afterwards).  This reduces computation
   and can improve the signal‑to‑noise ratio.

The function returns a dense `np.ndarray` of the same shape as the input matrix,
ready for the two evaluation functions supplied in the competition.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

import scprep
import graphtools


def _ensure_sparse(mat):
    """Make sure the diffusion operator is a scipy.sparse matrix."""
    if sp.issparse(mat):
        return mat
    # Convert dense to CSR – safe because the matrix is usually very sparse.
    return sp.csr_matrix(mat)


def magic_denoise(
    X,
    *,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "exact",  # "exact" or "approximate"
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    apply_anscombe: bool = True,
    min_counts_per_gene: int = 0,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a diffusion‑based approach.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn : int, default 10
        Number of nearest neighbours for the diffusion graph.
    t : int, default 2
        Diffusion time (number of diffusion operator multiplications).
    n_pca : int, default 50
        Number of principal components used for the neighbour search.
    solver : {{'exact', 'approximate'}}, default 'exact'
        Whether to use the exact diffusion (memory‑heavy but more accurate) or
        the low‑rank approximation used by the original MAGIC implementation.
    decay : float, default 0.5
        Distance‑decay exponent for the kernel (smaller values give a tighter
        neighbourhood).
    knn_max : int or None, default ``knn*3``
        Upper bound on the number of neighbours considered during the approximate
        neighbour search.
    random_state : int or None, default None
        Random seed for reproducibility of the neighbour search.
    n_jobs : int, default 2
        Number of CPU threads used by the neighbour search.
    apply_anscombe : bool, default True
        Use the Anscombe transform (sqrt(x+3/8)) instead of plain sqrt.  This
        better stabilises the variance of Poisson‑distributed counts.
    min_counts_per_gene : int, default 0
        If >0, genes whose total count across all cells is below this threshold
        are temporarily removed before building the graph (they are re‑added as
        zero columns after diffusion).  This speeds up the computation without
        dramatically affecting performance.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Additional unused keyword arguments (kept for API compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix.
    """
    # --------------------------------------------------------------------- #
    # 1.  Convert to a dense float array (the graph code expects dense input)
    # --------------------------------------------------------------------- #
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------------- #
    # 2.  Optional gene filtering (removes very low‑count genes from the graph)
    # --------------------------------------------------------------------- #
    if min_counts_per_gene > 0:
        gene_mask = X_arr.sum(axis=0) >= min_counts_per_gene
    else:
        gene_mask = np.ones(n_genes, dtype=bool)

    if not gene_mask.all():
        X_filt = X_arr[:, gene_mask]
        if verbose:
            removed = n_genes - gene_mask.sum()
            print(f"[magic_denoise] Filtering out {removed} low‑count genes.")
    else:
        X_filt = X_arr

    # --------------------------------------------------------------------- #
    # 3.  Variance‑stabilising transform
    # --------------------------------------------------------------------- #
    if apply_anscombe:
        shift = 3.0 / 8.0   # Anscombe constant
    else:
        shift = 0.5         # simple Freeman–Tukey shift

    X_sqrt = np.sqrt(X_filt + shift)

    # --------------------------------------------------------------------- #
    # 4.  Library‑size normalisation **in sqrt‑space**
    # --------------------------------------------------------------------- #
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,          # each cell sums to exactly 1 after normalisation
        return_library_size=True,
    )
    # libsize = sum_g sqrt(x_g + shift) for each cell (shape (n_cells,))

    # --------------------------------------------------------------------- #
    # 5.  Build the diffusion graph (using Graphtools)
    # --------------------------------------------------------------------- #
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

    diff_op = _ensure_sparse(graph.diff_op)   # sparse, row‑stochastic

    # --------------------------------------------------------------------- #
    # 6.  Choose the data matrix that will be diffused
    # --------------------------------------------------------------------- #
    if solver == "approximate":
        # low‑rank approximation (fast, uses graph.data_nu)
        data = graph.data_nu
        need_inverse = True
    else:
        # exact – use the full normalised matrix
        data = graph.data
        need_inverse = False

    # Convert to dense for the diffusion loop (still only (cells × genes) matrix)
    data_imputed = scprep.utils.toarray(data)

    # --------------------------------------------------------------------- #
    # 7.  Diffusion – repeated multiplication with the sparse diffusion operator
    # --------------------------------------------------------------------- #
    if verbose:
        print(f"[magic_denoise] Diffusing for t={t} steps "
              f"(solver={solver!r}, knn={knn})")
    for step in range(t):
        # left‑multiplication by a row‑stochastic matrix preserves the per‑cell
        # sum (which stays equal to 1 in sqrt‑space)
        data_imputed = diff_op.dot(data_imputed)

    # --------------------------------------------------------------------- #
    # 8.  (Approximate solver only) Map back from the low‑rank space
    # --------------------------------------------------------------------- #
    if need_inverse:
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------------------- #
    # 9.  Inverse the library‑size normalisation **before** squaring
    # --------------------------------------------------------------------- #
    # Multiply by the original sqrt‑library size to get back to the original
    # sqrt‑scale, then apply the analytical inverse of the Anscombe transform.
    # The multiplication is performed column‑wise (genes).
    data_imputed = data_imputed * libsize[:, np.newaxis]

    # Analytic inverse of sqrt(x + shift)  →  (x)^2 – shift
    data_imputed = np.square(data_imputed) - shift

    # Small negative values can appear because of the shift; clip to zero.
    np.maximum(data_imputed, 0.0, out=data_imputed)

    # --------------------------------------------------------------------- #
    # 10.  Re‑insert any genes that were filtered out (as all‑zero columns)
    # --------------------------------------------------------------------- #
    if not gene_mask.all():
        full_denoised = np.zeros_like(X_arr)
        full_denoised[:, gene_mask] = data_imputed
        data_imputed = full_denoised

    # --------------------------------------------------------------------- #
    # 11.  Return the denoised matrix (dense np.ndarray, same shape as X)
    # --------------------------------------------------------------------- #
    if verbose:
        print("[magic_denoise] Finished – returning denoised matrix.")
    return data_imputed
