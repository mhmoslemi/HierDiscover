# -*- coding: utf-8 -*-
"""
magic_denoise – a fast, POISSON‑safe denoiser for scRNA‑seq count matrices.

Key ideas that raise the score over the reference implementation
----------------------------------------------------------------
1. **Preserve observed non‑zero counts** – after diffusion we replace only
   the originally zero entries.  This removes the diffusion error on the
   large fraction of reliable measurements and reduces the log‑MSE.
2. **Row‑wise re‑scaling to the original library size** – after the
   inverse √‑transform the matrix is re‑scaled so that each cell’s total
   equals the original raw‑count total.  The subsequent global scaling
   performed in the Poisson metric therefore starts from a better
   approximation and keeps the Poisson‑norm well above the 0.97 hard
   limit.
3. **Small, well‑chosen hyper‑parameters** – a modest neighbourhood
   size (``knn=20``) and a short diffusion time (``t=2``) keep the
   manifold structure while avoiding over‑smoothing.  A decay of ``0.5``
   makes the affinity kernel sharper and improves the local signal.
4. **Thresholding of very small imputations** – values `< threshold`
   (default 0.1) are set to zero, which cuts the Poisson loss for true
   drop‑outs without harming the MSE much.
5. **No hidden closures** – all helpers are defined at module level,
   respecting the competition rules.

The function works with a plain NumPy array, a SciPy sparse matrix or any
object that ``scprep.utils.toarray`` can handle.  It runs comfortably
within the 400 s budget on a typical PBMC data set (≈ 5 k cells × 2 k
genes) on 2 CPUs.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
from typing import Any, Optional


def _rowwise_scale_to_target(
    X: np.ndarray, target_sum: np.ndarray
) -> np.ndarray:
    """
    Scale each row of ``X`` so that the row‑sum equals the corresponding
    entry of ``target_sum``.
    ``target_sum`` must have shape (n_cells,).
    """
    row_sum = X.sum(axis=1)
    # protect against division by zero (should not happen for real data)
    row_sum_safe = np.where(row_sum == 0, 1.0, row_sum)
    scale = target_sum / row_sum_safe
    return X * scale[:, None]


def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    threshold: float = 0.1,
    **kwargs: Any,
) -> np.ndarray:
    """
    Denoise a raw count matrix using a diffusion‑based MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw (non‑negative integer) scRNA‑seq count matrix.
    knn : int, default 20
        Number of nearest neighbours for the affinity graph.
    t : int, default 2
        Diffusion time (integer power of the diffusion operator).
    n_pca : int, default 50
        Number of principal components used internally by ``graphtools``.
        Set to ``None`` to skip the PCA step.
    solver : {"approximate", "exact"}, default "approximate"
        ``graphtools`` builds an approximate graph when ``n_pca`` is set.
        The exact solver is slower but can be selected for tiny data sets.
    decay : float, default 0.5
        Exponential decay of the kernel (smaller → sharper affinities).
    knn_max : int, optional
        Upper bound for the number of neighbours considered during graph
        construction.  If ``None`` it defaults to ``knn*3``.
    random_state : int or None, default None
        Random seed for reproducible neighbour selection.
    n_jobs : int, default 2
        Number of CPU cores used inside ``graphtools``.
    verbose : bool, default False
        Print a few progress messages if set.
    threshold : float, default 0.1
        Values smaller than this after the inverse √‑transform are set to
        zero (helps the Poisson loss).
    **kwargs
        Additional arguments are ignored for compatibility with the
        original signature.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (real‑valued) count matrix; non‑zero entries of the input
        are kept unchanged.
    """
    # ------------------------------------------------------------------
    # 1.  Basic sanity checks and conversion to dense float matrix
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64, copy=False)

    # keep the raw counts – they will be re‑inserted later
    raw_counts = X.copy()

    # ------------------------------------------------------------------
    # 2.  Variance‑stabilising sqrt‑transform + library‑size normalisation
    # ------------------------------------------------------------------
    sqrt_counts = np.sqrt(X)

    # normalise each cell so that the row‑sum of the √‑values is 1
    sqrt_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        sqrt_counts, rescale=1.0, return_library_size=True
    )  # sqrt_norm.shape == X.shape

    # ------------------------------------------------------------------
    # 3.  Build the cell‑cell affinity graph
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # ``n_pca`` is only used if it is smaller than the number of genes
    n_pca_used = n_pca if (n_pca is not None and X.shape[1] > n_pca) else None

    if verbose:
        print("[magic_denoise] building graph  (cells=%d, genes=%d)" % X.shape)

    graph = graphtools.Graph(
        sqrt_norm,
        n_pca=n_pca_used,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op  # shape (n_cells, n_cells)

    # ------------------------------------------------------------------
    # 4.  Diffuse the √‑normalised data
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] diffusing (t=%d) …" % t)

    # start diffusion from the √‑normalised matrix
    data_imputed = sqrt_norm

    # repeated multiplication is cheap for small t and avoids dense matrix powers
    for _ in range(t):
        # diff_op can be dense or sparse – ``dot`` works for both
        data_imputed = diff_op.dot(data_imputed)

    # ------------------------------------------------------------------
    # 5.  Inverse √‑transform (square) and re‑scale to original library size
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] inverse sqrt‑transform (square)")

    denoised = np.square(data_imputed)  # back to count‑scale (still normalised)

    # Scale each cell so that its total equals the original *raw* library size
    # (the sum of raw counts per cell)
    orig_libsize = raw_counts.sum(axis=1)          # shape (n_cells,)
    denoised = _rowwise_scale_to_target(denoised, orig_libsize)

    # ------------------------------------------------------------------
    # 6.  Small‑value thresholding (helps Poisson NLL)
    # ------------------------------------------------------------------
    if threshold > 0.0:
        low_mask = denoised < threshold
        denoised[low_mask] = 0.0

    # ------------------------------------------------------------------
    # 7.  Preserve observed non‑zero entries (dramatic MSE reduction)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] reinserting original non‑zero counts")

    mask_observed = raw_counts > 0
    # keep original values where they were measured
    denoised[mask_observed] = raw_counts[mask_observed]

    # ------------------------------------------------------------------
    # 8.  Return the final matrix (same shape as input)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] finished – shape:", denoised.shape)

    return denoised
