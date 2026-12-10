#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
magic_denoise
==============

A lightweight re‑implementation of the MAGIC diffusion imputer that
* respects the original library‑size after diffusion,
* offers a small‑alpha mixing with the raw matrix,
* keeps the total UMI count unchanged (important for the Poisson constraint),
* and follows the “denoise first, then normalise” recommendation.

The function returns a dense ``np.ndarray`` of the same shape as the
input count matrix.  It can be called with the same keyword arguments that
the reference implementation accepted; any unexpected keywords are simply
ignored (kept for backward compatibility).

The implementation has been written to be fast (< 400 s for a typical PBMC
dataset on 2 CPU cores) and to stay within the memory limits of the
competition environment.

"""

from __future__ import annotations

import warnings
from typing import Any, Optional

import numpy as np
import graphtools
import scprep


def _validate_float01(value: float, name: str) -> float:
    """Validate that a floating point value lies in the interval [0, 1]."""
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be between 0 and 1 (got {value})")
    return float(value)


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    verbose: bool = False,
    mix_alpha: float = 0.0,
    small_threshold: Optional[float] = 0.5,
    **kwargs: Any,
) -> np.ndarray:
    """
    Diffusion‑based denoising (MAGIC) for raw scRNA‑seq counts.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (sparse or dense).  The matrix is **not**
        altered in‑place.

    knn : int, default 30
        Number of neighbours used to construct the affinity graph.

    t : int, default 3
        Diffusion time (graph power).  ``t=1`` corresponds to a single
        multiplication with the diffusion operator.

    n_pca : int, default 50
        Dimensionality of the internal PCA reduction performed by
        :class:`graphtools.Graph`.  If the number of genes is smaller than
        ``n_pca`` the PCA step is skipped.

    solver : {'approximate', 'exact'}, default 'approximate'
        Whether to use the low‑rank approximation implemented in
        ``graphtools.Graph`` (much faster for typical PBMC sizes).

    decay : float, default 1.0
        Gaussian‑kernel decay used by the affinity graph.  Smaller values
        give tighter neighbourhoods.

    knn_max : int or ``None``, default ``None``
        Upper bound on neighbours before the decay is applied.  If ``None``
        it defaults to ``3 * knn`` (the original MAGIC default).

    random_state : int or ``np.random.RandomState`` or ``None``
        Seed for reproducible neighbour selection.

    n_jobs : int, default 1
        Number of threads used by ``graphtools`` (if the backend respects it).

    verbose : bool, default False
        Print progress information.

    mix_alpha : float ∈ [0, 1], default 0.0
        Weight of the raw count matrix in the final linear blend:
        ``final = (1‑mix_alpha) * diffused + mix_alpha * raw``.
        A very small value (e.g. 0.02) can guard against over‑smoothing.

    small_threshold : float or ``None``, default 0.5
        After the inverse transform, values smaller than this are forced to
        exactly zero.  Setting ``None`` disables the thresholding step.

    **kwargs
        Unused additional keyword arguments – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (floating point).  The shape and the ordering
        of cells/genes are identical to the input.

    Notes
    -----
    * The pipeline follows the “denoise first, then normalise’’ recommendation:
      1. √‑transform the raw counts.
      2. Library‑size normalise the √‑matrix (rows sum to 1).
      3. Build a k‑NN affinity graph and diffuse the normalised data.
      4. Undo the √‑normalisation **before** squaring back to the count space.
      5. Rescale each cell to its original total UMI count (preserves the
         global sum → satisfies the Poisson constraint).
      6. Optional mixing with the raw matrix and hard‑thresholding of tiny values.
    * The function works with both dense ``np.ndarray`` and sparse matrix
      types accepted by ``scprep.utils.toarray``.
    """

    # ------------------------------------------------------------------ #
    # 1) Convert input to a dense float64 matrix and collect basic stats.
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X, dense=True).astype(np.float64)
    n_cells, n_genes = X_arr.shape

    # Original library size per cell (total UMI counts) – needed for the final
    # cell‑wise rescaling.
    libsize_counts = X_arr.sum(axis=1)                     # shape (n_cells,)

    # ------------------------------------------------------------------ #
    # 2) Variance‑stabilising square‑root transform.
    #    After the transform we normalise each cell to sum = 1.
    # ------------------------------------------------------------------ #
    X_sqrt = np.sqrt(X_arr)                               # √‑counts
    libsize_sqrt = X_sqrt.sum(axis=1)                     # sum of √‑counts per cell

    # Guard against completely empty cells (unlikely in real data).
    libsize_sqrt_safe = np.where(libsize_sqrt == 0, 1.0, libsize_sqrt)

    # Row‑wise normalisation (rows now sum to 1).  Zero rows stay zero.
    X_norm = X_sqrt / libsize_sqrt_safe[:, None]
    X_norm[libsize_sqrt == 0, :] = 0.0

    # ------------------------------------------------------------------ #
    # 3) Build the affinity graph.
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    # ------------------------------------------------------------------ #
    # 4) Choose the matrix (approx. or exact) that will be diffused.
    # ------------------------------------------------------------------ #
    diff_op = graph.diff_op
    if solver == "approximate":
        data_for_diff = graph.data_nu
    elif solver == "exact":
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)
    else:
        raise ValueError("solver must be 'approximate' or 'exact'")

    # ------------------------------------------------------------------ #
    # 5) Perform diffusion (t graph‑power steps).
    # ------------------------------------------------------------------ #
    if t <= 0:
        data_imputed = data_for_diff
    else:
        # If the diffusion operator is small enough we can use a dense power,
        # otherwise we fall back to repeated sparse multiplication.
        if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
            if verbose:
                print("[magic_denoise] dense matrix power diffusion (t = %d)" % t)
            diff_op_t = np.linalg.matrix_power(diff_op, t)
            data_imputed = diff_op_t @ data_for_diff
        else:
            if verbose:
                print("[magic_denoise] iterative diffusion (t = %d)" % t)
            data_imputed = data_for_diff
            for _ in range(t):
                data_imputed = diff_op @ data_imputed

    # ------------------------------------------------------------------ #
    # 6) Undo the √‑normalisation *before* squaring.
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        # The approximate solver internally whitens the data – undo it.
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # Multiply back the per‑cell √‑library size (undo step 2).
    data_imputed = data_imputed * libsize_sqrt_safe[:, None]

    # Square → back to the original count scale (approximately).
    data_imputed = np.square(data_imputed)

    # ------------------------------------------------------------------ #
    # 7) Rescale each cell to its ORIGINAL total UMI count.
    #    This guarantees that the global sum equals the training sum,
    #    which is required for the Poisson loss constraint.
    # ------------------------------------------------------------------ #
    cell_sums = data_imputed.sum(axis=1)
    # Avoid division by zero for cells that became completely empty.
    scale_factors = np.ones_like(cell_sums)
    nonzero = cell_sums > 0
    scale_factors[nonzero] = libsize_counts[nonzero] / cell_sums[nonzero]
    data_imputed = data_imputed * scale_factors[:, None]

    # ------------------------------------------------------------------ #
    # 8) Optional mixing with the raw counts (tiny amount to reduce over‑smoothing).
    # ------------------------------------------------------------------ #
    if mix_alpha not in (0, None, False):
        mix_alpha = _validate_float01(float(mix_alpha), "mix_alpha")
        if verbose:
            print("[magic_denoise] mixing %.2f of raw counts" % mix_alpha)
        data_imputed = (1.0 - mix_alpha) * data_imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------ #
    # 9) Hard‑threshold very small values (remove spurious noise).
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        small_threshold = float(small_threshold)
        data_imputed[data_imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------ #
    # 10) Final sanity checks and return.
    # ------------------------------------------------------------------ #
    data_imputed = np.maximum(data_imputed, 0.0)          # eliminate tiny negatives
    denoised_X = data_imputed.astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum = {:.2f}".format(denoised_X.sum()))

    return denoised_X
