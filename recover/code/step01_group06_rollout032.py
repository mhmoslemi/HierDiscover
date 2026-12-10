"""Magic‑style denoising with reversed normalisation order.

The algorithm:

1.  sqrt‑transform counts (variance stabilisation)
2.  construct a k‑NN graph on the sqrt data (no library‑size normalisation)
3.  diffuse the data (t diffusion steps)
4.  square the diffused data to return to count space
5.  re‑scale each cell to its original library size
6.  (optional) set very small values (<1) to zero – improves Poisson NLL

The function returns a dense ``np.ndarray`` of the same shape as the input.
"""

from __future__ import annotations

import warnings
from typing import Any, Optional

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import sklearn.metrics  # imported for the evaluation script (not used here)


def _sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Variance‑stabilising square‑root transform."""
    # ``np.sqrt`` works on floats and leaves zeros untouched.
    return np.sqrt(mat)


def _inverse_sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Inverse of the square‑root transform (simply square)."""
    return np.square(mat)


def _rowwise_scale_to_target(
    mat: np.ndarray, target_sums: np.ndarray, eps: float = 1e-12
) -> np.ndarray:
    """Scale each row so that its sum equals the corresponding entry in ``target_sums``.

    Parameters
    ----------
    mat : np.ndarray, shape (n_cells, n_genes)
        Matrix that will be scaled (non‑negative).
    target_sums : np.ndarray, shape (n_cells,)
        Desired row sums (e.g. original library sizes).
    eps : float, optional
        Small constant to avoid division‑by‑zero.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Scaled matrix.
    """
    row_sums = mat.sum(axis=1)
    # Guard against rows that became all zeros after diffusion.
    scale = np.zeros_like(row_sums, dtype=mat.dtype)
    nonzero = row_sums > eps
    # For rows with non‑zero sum compute scaling factor.
    scale[nonzero] = target_sums[nonzero] / row_sums[nonzero]
    # Broadcast the scaling factor to each column.
    mat = mat * scale[:, None]
    return mat


def _threshold_small_values(mat: np.ndarray, threshold: float = 1.0) -> np.ndarray:
    """Set entries smaller than ``threshold`` to zero (helps Poisson NLL)."""
    mat[mat < threshold] = 0.0
    return mat


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 2.0,
    solver: str = "approximate",
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    threshold_small: bool = True,
    threshold: float = 1.0,
    **kwargs: Any,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based (MAGIC‑like) approach
    with *reversed* normalisation order (diffuse first, normalise later).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn : int, default 10
        Number of nearest neighbours for the affinity graph.
    t : int, default 3
        Number of diffusion steps (power of the diffusion operator).
    n_pca : int, default 50
        Number of principal components used for neighbour search.
        Ignored if the number of genes is ≤ ``n_pca``.
    decay : float, default 2.0
        Kernel decay – larger values give a more local affinity.
    solver : {"approximate", "exact"}, default "approximate"
        *approximate* – diffusion is performed in the reduced PCA space
        and mapped back with ``inverse_transform`` (fast, low memory).  
        *exact* – diffusion acts on the full matrix (more accurate, slower).
    knn_max : int or None, default None
        Upper bound for neighbours considered during graph construction.
        If ``None`` it is set to ``3 * knn``.
    random_state : int or None
        Seed for the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    verbose : bool, default False
        Print diagnostic information.
    threshold_small : bool, default True
        If ``True`` set values < ``threshold`` to zero (improves Poisson loss).
    threshold : float, default 1.0
        Cut‑off for the small‑value threshold.
    **kwargs
        Additional arguments are ignored (kept for API compatibility).

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, same shape as ``X``.
    """
    # ------------------------------------------------------------------ #
    # 1. Convert input to a dense float64 matrix
    # ------------------------------------------------------------------ #
    X_dense = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape:", X_dense.shape)

    # ------------------------------------------------------------------ #
    # 2. Preserve original library sizes (row sums) – we will restore them
    #    after diffusion.
    # ------------------------------------------------------------------ #
    original_libsize = X_dense.sum(axis=1)   # shape (n_cells,)

    # ------------------------------------------------------------------ #
    # 3. Variance‑stabilising square‑root transform (no library normalisation)
    # ------------------------------------------------------------------ #
    X_sqrt = _sqrt_transform(X_dense)

    # ------------------------------------------------------------------ #
    # 4. Build the k‑NN affinity graph on the sqrt data
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    n_pca_use = n_pca if X_sqrt.shape[1] > n_pca else None

    if verbose:
        print("[magic_denoise] Constructing graph (knn=%d, n_pca=%s) …" % (knn, n_pca_use))

    graph = graphtools.Graph(
        X_sqrt,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    if verbose:
        print("[magic_denoise] Graph built – vertices:", graph.n_vertices)

    # ------------------------------------------------------------------ #
    # 5. Choose data representation for diffusion
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data = graph.data_nu                # low‑dim PCA representation
        if verbose:
            print("[magic_denoise] Using approximate diffusion (data_nu shape:",
                  data.shape, ")")
    elif solver == "exact":
        data = graph.data                    # full‑dim representation
        if verbose:
            print("[magic_denoise] Using exact diffusion (data shape:",
                  data.shape, ")")
    else:
        raise ValueError("solver must be 'approximate' or 'exact'")

    # Ensure dense matrix for the multiplication loop
    data_imputed = np.asarray(data, dtype=np.float64, copy=False)

    # ------------------------------------------------------------------ #
    # 6. Diffusion – apply the Markov operator t times
    # ------------------------------------------------------------------ #
    diff_op = graph.diff_op  # sparse (n_cells × n_cells) Markov matrix
    if verbose:
        print("[magic_denoise] Diffusing for t =", t, "step(s) …")
    for step in range(t):
        data_imputed = diff_op.dot(data_imputed)
        if verbose:
            print(f"    step {step + 1}/{t} – row‑wise mean:",
                  np.mean(data_imputed, axis=0).mean())

    # ------------------------------------------------------------------ #
    # 7. If we diffused in the reduced space, map back to the original space
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)
        if verbose:
            print("[magic_denoise] Inverse‑transform back to sqrt‑space – shape:",
                  data_imputed.shape)

    # ------------------------------------------------------------------ #
    # 8. Inverse the sqrt transform (square) → back to count‑like scale
    # ------------------------------------------------------------------ #
    X_imputed = _inverse_sqrt_transform(data_imputed)

    # ------------------------------------------------------------------ #
    # 9. Restore original library sizes (row‑wise scaling)
    # ------------------------------------------------------------------ #
    X_scaled = _rowwise_scale_to_target(X_imputed, original_libsize)

    # ------------------------------------------------------------------ #
    # 10. Small‑value threshold (helps Poisson NLL)
    # ------------------------------------------------------------------ #
    if threshold_small:
        X_scaled = _threshold_small_values(X_scaled, threshold=threshold)

    # ------------------------------------------------------------------ #
    # 11. Final safety – clip any negative artefacts (should not happen)
    # ------------------------------------------------------------------ #
    np.maximum(X_scaled, 0.0, out=X_scaled)

    if verbose:
        print("[magic_denoise] Finished – final matrix stats:",
              X_scaled.min(), X_scaled.max(), X_scaled.mean(),
              "total sum:", X_scaled.sum())

    return X_scaled
