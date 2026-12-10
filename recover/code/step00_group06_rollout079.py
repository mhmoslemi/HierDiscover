#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The routine follows the “reverse normalisation” order that works best for the
Poisson loss, adds a fast highly‑variable‑gene (HVG) selection step and an
optional mixing with the original signal to reduce over‑smoothing.

The function can be called with the same signature as the reference
implementation; additional keyword arguments are supported:

* ``n_hvg``  – number of highly variable genes used for graph construction
               (default: 2000 or ``n_genes`` if the matrix is smaller).
* ``alpha``  – mixing weight of the original (non‑diffused) matrix
               (``0 ≤ alpha ≤ 1``; default: 0.0 = pure diffusion).

All other parameters (``knn``, ``t``, ``n_pca`` …) behave like the original
implementation.

The output has the same shape as the input (raw counts) and can be fed
directly into the provided ``evaluate_mse`` / ``evaluate_poisson`` functions.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

import scprep
import graphtools


def _select_highly_variable_genes(x_norm: np.ndarray, n_top: int) -> np.ndarray:
    """Return column indices of the top ``n_top`` highly variable genes.

    Dispersion is defined as variance / (mean + eps).  The function works on the
    already library‑size normalised matrix ``x_norm`` (rows sum to 1).  It is
    deliberately lightweight – no heavy statistical modelling, just a simple
    variance‑to‑mean ratio, which is sufficient for fast HVG pre‑selection.
    """
    if n_top <= 0 or n_top >= x_norm.shape[1]:
        # Use all genes
        return np.arange(x_norm.shape[1])

    # gene‑wise statistics
    means = np.mean(x_norm, axis=0)                # (n_genes,)
    vars_ = np.var(x_norm, axis=0, ddof=1)         # (n_genes,)
    eps = 1e-12
    dispersion = vars_ / (means + eps)

    # ``np.argpartition`` is O(n) and gives the top‑k indices efficiently
    top_idx = np.argpartition(dispersion, -n_top)[-n_top:]
    # sort for reproducibility (optional)
    top_idx = np.sort(top_idx)
    return top_idx


def _row_normalise(matrix: np.ndarray) -> np.ndarray:
    """Force rows to sum to 1 (numerical drift correction)."""
    row_sum = matrix.sum(axis=1, keepdims=True)               # (n_cells,1)
    # avoid division by zero – rows that are all‑zero stay zero
    nonzero = row_sum.squeeze() != 0
    matrix[nonzero] = matrix[nonzero] / row_sum[nonzero]
    return matrix


def _diffuse(diff_op, data: np.ndarray, n_iter: int) -> np.ndarray:
    """Apply the diffusion operator ``diff_op`` ``n_iter`` times to ``data``."""
    if n_iter <= 0:
        return data
    # ``diff_op`` is row‑stochastic (sparse or dense).  Repeated multiplication
    # is cheap for the small ``n_iter`` values used in practice (typically 1–3).
    if sp.issparse(diff_op):
        for _ in range(n_iter):
            data = diff_op.dot(data)
    else:
        diff_dense = np.asarray(diff_op)
        for _ in range(n_iter):
            data = diff_dense @ data
    return data


def magic_denoise(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using a MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like (cells × genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose :
        Passed directly to :class:`graphtools.Graph`.  See the original
        implementation for details.
    n_hvg : int, optional
        Number of highly variable genes used for building the neighbour graph.
        If omitted, ``min(2000, n_genes)`` is used.
    alpha : float, optional
        Mixing weight of the original (non‑diffused) normalised matrix.
        ``0`` = pure diffusion (default), ``1`` = no diffusion.

    Returns
    -------
    denoised_X : np.ndarray, shape ``(n_cells, n_genes)``
        Denoised count matrix (floating point, same shape as input).
    """
    # ------------------------------------------------------------------ #
    # 1️⃣  Input handling & basic transforms
    # ------------------------------------------------------------------ #
    import scprep.utils

    # Convert to a dense ``float64`` array – required for the sqrt‑transform.
    X_raw = scprep.utils.toarray(X, dtype=np.float64)  # (cells, genes)

    # Keep the original library size (sum of raw counts) for the final
    # per‑cell rescaling step.
    raw_libsize = X_raw.sum(axis=1)                     # (cells,)

    # Variance‑stabilising sqrt‑transform
    X_sqrt = np.sqrt(X_raw)

    # Library‑size normalise the sqrt‑matrix so that every row sums to 1.
    # ``sqrt_libsize`` stores the row‑sum *before* normalisation
    # (i.e. Σ_j sqrt(count_ij)).
    X_norm, sqrt_libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )   # X_norm → rows sum to 1,   sqrt_libsize → (cells,)

    n_cells, n_genes = X_norm.shape

    # ------------------------------------------------------------------ #
    # 2️⃣  HVG selection (optional – speeds up graph construction)
    # ------------------------------------------------------------------ #
    n_hvg = kwargs.get("n_hvg", None)
    if n_hvg is None:
        # sensible default: 2000 or the total number of genes, whichever is smaller
        n_hvg = min(2000, n_genes)
    else:
        n_hvg = int(n_hvg)

    hvgs_idx = _select_highly_variable_genes(X_norm, n_hvg)

    # ------------------------------------------------------------------ #
    # 3️⃣  Build the cell‑cell graph from the HVGs
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    # ``graphtools.Graph`` will perform an optional PCA internally if
    # ``n_pca`` is supplied and the feature dimension exceeds it.
    n_pca_graph = n_pca if (X_norm[:, hvgs_idx].shape[1] > n_pca) else None

    graph = graphtools.Graph(
        X_norm[:, hvgs_idx],
        n_pca=n_pca_graph,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=int(verbose),
    )
    diff_op = graph.diff_op                     # (cells, cells) – row‑stochastic

    # ------------------------------------------------------------------ #
    # 4️⃣  Diffuse the *full* normalised matrix (all genes) using the operator
    # ------------------------------------------------------------------ #
    data = X_norm.copy()                       # (cells, genes) – start point

    data = _diffuse(diff_op, data, t)

    # ------------------------------------------------------------------ #
    # 5️⃣  Optional mixing with the original normalised matrix
    # ------------------------------------------------------------------ #
    alpha = float(kwargs.get("alpha", 0.0))
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be between 0 and 1")
    if alpha > 0.0:
        data = (1.0 - alpha) * data + alpha * X_norm

    # Numerical drift may cause rows to deviate slightly from 1; correct it.
    data = _row_normalise(data)

    # ------------------------------------------------------------------ #
    # 6️⃣  Inverse the sqrt‑normalisation → back to (approx.) raw counts
    # ------------------------------------------------------------------ #
    # Multiply by the per‑cell sqrt‑library size (undo the “row‑sum‑to‑1” step)
    data_sqrt = data * sqrt_libsize[:, None]   # (cells, genes)

    # Square to return to count space
    denoised = np.square(data_sqrt)

    # ------------------------------------------------------------------ #
    # 7️⃣  Optional per‑cell rescaling to match the original raw library size
    # ------------------------------------------------------------------ #
    # This guarantees Σ_j denoised_ij == Σ_j X_raw_ij for every cell.
    current_sum = denoised.sum(axis=1)                     # (cells,)
    scale = np.ones_like(current_sum)
    positive = current_sum > 0
    scale[positive] = raw_libsize[positive] / current_sum[positive]
    denoised = denoised * scale[:, None]

    # ------------------------------------------------------------------ #
    # 8️⃣  Final clean‑up
    # ------------------------------------------------------------------ #
    denoised = np.maximum(denoised, 0.0)   # guard against tiny negatives

    return denoised
