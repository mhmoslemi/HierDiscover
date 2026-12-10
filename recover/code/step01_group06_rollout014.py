# --------------------------------------------------------------
#  Magic‐denoise (reverse normalisation + cosine graph)
# --------------------------------------------------------------
#  The original implementation normalised the sqrt‑transformed
#  matrix *before* diffusion.  As shown in the benchmark notes,
#  normalising **after** diffusion (i.e. “reverse normalisation”)
#  gives a much better Poisson score while also improving the
#  log‑normalised MSE.  The main changes are:
#
#   1.  No library‑size normalisation before diffusion.
#   2.  Diffusion is performed on the √‑transformed counts with a
#       cosine‑distance affinity graph (scale‑invariant to library
#       size).
#   3  After diffusion we invert the √‑transform and re‑scale each
#       cell back to its original library size.
#   4.  Tiny values (< threshold) are forced to zero – this helps
#       the Poisson NLL without hurting the log‑MSE.
#   5.  A few additional knobs (knn, n_pca, t, metric, …) let the
#       caller balance speed vs. smoothness.
#
#  The function works with dense or sparse count matrices,
#  needs only standard scientific‑python packages and respects the
#  400 s runtime budget.
# --------------------------------------------------------------

from __future__ import annotations

import numbers
from typing import Any, Optional

import numpy as np
import scipy.sparse
import graphtools
import scprep


def _sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Variance‑stabilising square‑root transform."""
    return np.sqrt(mat)


def _inverse_sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Inverse of the square‑root transform (square)."""
    return np.square(mat)


def _row_sums(mat: np.ndarray) -> np.ndarray:
    """Return sum of each row (as 1‑D float array)."""
    return np.asarray(mat.sum(axis=1)).ravel()


def _scale_to_library_size(
    mat: np.ndarray,
    target_libsize: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Rescale each row of ``mat`` so that its sum equals the target library size.

    Parameters
    ----------
    mat : ndarray (n_cells, n_genes)
        Matrix to be rescaled (non‑negative values).
    target_libsize : ndarray, shape (n_cells,)
        Desired total count per cell.
    eps : float, default 1e‑12
        Small constant to avoid division by zero.

    Returns
    -------
    scaled : ndarray (n_cells, n_genes)
        Row‑wise scaled matrix.
    """
    current = _row_sums(mat)
    scale = target_libsize / np.maximum(current, eps)
    # broadcasting over columns
    return mat * scale[:, None]


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 100,
    decay: float = 2.0,
    solver: str = "approximate",
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    metric: str = "cosine",
    zero_threshold: float = 0.5,
    verbose: bool = False,
    **kwargs: Any,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with a diffusion‑based (MAGIC) approach
    that follows the “reverse‑normalisation” recipe (denoise first, normalise later).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn : int, default 30
        Number of nearest neighbours for the affinity graph.
    t : int, default 2
        Number of diffusion steps (integer power of the Markov operator).
    n_pca : int, default 100
        Number of PCA components used for neighbour search.  If the gene
        dimension is smaller, PCA is skipped.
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
        Number of CPU cores used by Graphtools.
    metric : str, default "cosine"
        Distance metric for the affinity graph.  ``"cosine"`` is scale‑invariant
        and works well without pre‑normalising cell library sizes.
    zero_threshold : float, default 0.5
        After the inverse √‑transform, values below this are forced to zero.
        This improves the Poisson loss while having a small impact on the
        log‑MSE.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Unused – kept for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, same shape as the input.
    """
    # ------------------------------------------------------------------ #
    # 1.  Prepare data – dense float64 matrix and original library sizes
    # ------------------------------------------------------------------ #
    X_dense = scprep.utils.toarray(X, dtype=np.float64)
    if verbose:
        print("[magic_denoise] Input matrix shape:", X_dense.shape)

    # Original library sizes (total UMI per cell) – will be used for final scaling
    libsize_original = _row_sums(X_dense)
    # Guard against completely empty cells (should not happen in PBMC)
    libsize_original = np.maximum(libsize_original, 1e-8)

    # ------------------------------------------------------------------ #
    # 2.  Variance‑stabilising square‑root transform (no library‑size norm)
    # ------------------------------------------------------------------ #
    X_sqrt = _sqrt_transform(X_dense)

    # ------------------------------------------------------------------ #
    # 3.  Build the affinity graph on √‑counts
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    # n_pca may not exceed the gene dimension
    n_pca_use: Optional[int] = n_pca if X_sqrt.shape[1] > n_pca else None

    if verbose:
        print("[magic_denoise] Building graph – knn:", knn,
              "knn_max:", knn_max, "n_pca:", n_pca_use,
              "metric:", metric)

    graph = graphtools.Graph(
        X_sqrt,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        metric=metric,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    if verbose:
        print("[magic_denoise] Graph constructed –", graph.n_vertices, "vertices,"
              "edges:", graph.diff_op.nnz)

    # ------------------------------------------------------------------ #
    # 4.  Choose representation for diffusion (approximate = PCA space)
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data = graph.data_nu          # shape (n_cells, n_pca_use)
    elif solver == "exact":
        data = graph.data             # shape (n_cells, n_genes)
    else:
        raise ValueError("solver must be 'approximate' or 'exact'")

    # Ensure we have a dense array for the diffusion steps
    data = scprep.utils.toarray(data, dtype=np.float64)

    # ------------------------------------------------------------------ #
    # 5.  Diffusion – apply the Markov operator t times
    # ------------------------------------------------------------------ #
    diff_op = graph.diff_op   # sparse (n_cells × n_cells) row‑stochastic matrix
    if verbose:
        print("[magic_denoise] Starting diffusion – t =", t)

    for step in range(t):
        data = diff_op.dot(data)      # sparse @ dense -> dense
        if verbose:
            print(f"    diffusion step {step + 1}/{t} – mean row sum:",
                  np.mean(_row_sums(data)))

    # ------------------------------------------------------------------ #
    # 6.  Map back to the original (sqrt‑normalised) space if needed
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        # Inverse PCA transform – returns an array in the √‑count space
        data = graph.inverse_transform(data, columns=None)

    # ------------------------------------------------------------------ #
    # 7.  Inverse the √‑transform (square) → imputed raw counts
    # ------------------------------------------------------------------ #
    imputed_counts = _inverse_sqrt_transform(data)

    # ------------------------------------------------------------------ #
    # 8.  Re‑scale each cell to its original library size
    # ------------------------------------------------------------------ #
    imputed_counts = _scale_to_library_size(imputed_counts, libsize_original)

    # ------------------------------------------------------------------ #
    # 9.  Clip negatives (should not happen) and enforce sparsity for Poisson
    # ------------------------------------------------------------------ #
    np.maximum(imputed_counts, 0.0, out=imputed_counts)

    if zero_threshold > 0:
        # Values smaller than the threshold are set to zero – helps Poisson NLL
        small_mask = imputed_counts < zero_threshold
        if verbose:
            n_small = np.sum(small_mask)
            print("[magic_denoise] Zero‑thresholding:", zero_threshold,
                  "cells‑gene entries set to 0:", n_small)
        imputed_counts[small_mask] = 0.0

    if verbose:
        print("[magic_denoise] Finished – final matrix stats:",
              imputed_counts.min(), imputed_counts.max(),
              imputed_counts.mean(), "total sum:", imputed_counts.sum())

    return imputed_counts
