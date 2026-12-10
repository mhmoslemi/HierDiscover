# -*- coding: utf-8 -*-
"""magic_denoise – a fast, reproducible MAGIC‑style imputer.

The routine works on raw (integer) count matrices.  The steps are
  1.  variance‑stabilising sqrt‑transform,
  2.  construction of a k‑NN graph (graphtools) on the transformed data,
  3.  diffusion of the transformed matrix,
  4.  inverse sqrt‑transform,
  5.  convex combination of the imputed values with the original counts
      (helps to keep the signal that is already observed),
  6.  optional shrinking of values that were originally zero
      (strongly improves the Poisson NLL),
  7.  rescaling each cell back to its original library size
      (the “reverse‑normalisation” required for the Poisson constraint).

All hyper‑parameters are exposed as keyword arguments so the caller can
experiment safely without touching the implementation.  The code only uses
NumPy, SciPy, scprep and graphtools – no file I/O or external services.

The function returns a dense ``np.ndarray`` with the same shape as the
input; the values are floating‑point “denoised counts” that can be fed
directly to the evaluation utilities provided in the competition.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools


def _make_graph(
    data: np.ndarray,
    knn: int,
    n_pca: Optional[int],
    knn_max: Optional[int],
    decay: float,
    random_state,
    n_jobs: int,
) -> graphtools.Graph:
    """Convenient wrapper around ``graphtools.Graph``."""
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        data,
        n_pca=n_pca if (n_pca is not None and data.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph


def _diffuse(diff_op: sp.spmatrix, data: np.ndarray, t: int, verbose: bool = False) -> np.ndarray:
    """Apply the diffusion operator `t` times.

    For very small `t` (≤ 3) and a dense operator we use a single
    matrix power to reduce the number of sparse–dense multiplications.
    Otherwise we iterate.
    """
    if t <= 0:
        return data

    # Grab a dense copy only when it is cheap (≤ 2000 cells)
    if t <= 3 and diff_op.shape[0] <= 2000:
        dense = diff_op.todense()
        op_t = np.linalg.matrix_power(dense, t)
        out = op_t @ data
        if verbose:
            print("[magic_denoise]  used dense matrix_power for diffusion")
        return out

    out = data
    for i in range(t):
        out = diff_op.dot(out)
        if verbose:
            print(f"[magic_denoise]  diffusion step {i+1}/{t}")
    return out


def magic_denoise(
    X,
    *,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    alpha: float = 0.85,
    zero_shrink: float = 0.25,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count data using a MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs : int / float
        Graph‑construction and diffusion hyper‑parameters (see
        ``graphtools.Graph``).

    alpha : float, default 0.85
        Weight of the imputed signal in the final convex combination:
        ``denoised = alpha * imputed + (1‑alpha) * original``.
        ``alpha = 1`` corresponds to pure diffusion, lower values keep
        more of the observed counts and usually improve MSE.

    zero_shrink : float, default 0.25
        Multiplicative factor applied **only** to entries that were
        zero in the original matrix.  Shrinking the predictions for
        dropout‑zero entries reduces the Poisson NLL dramatically while
        only marginally affecting MSE.

    verbose : bool
        Print a few progress messages (useful for debugging).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float‑valued denoised counts.  The array is dense and can be
        passed directly to the evaluation functions.
    """
    # --------------------------------------------------------------
    # 1.  Input handling & bookkeeping
    # --------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)  # dense float matrix
    if verbose:
        print("[magic_denoise] input shape:", X.shape)

    # Keep the original library sizes – they are needed for the final
    # “reverse normalisation”.
    libsize = X.sum(axis=1)
    # Guard against empty cells (should not happen in PBMC but be safe).
    libsize[libsize == 0] = 1.0

    # --------------------------------------------------------------
    # 2.  Variance stabilising transform (Freeman‑Tukey sqrt)
    # --------------------------------------------------------------
    # sqrt(x) already stabilises Poisson variance; we do not add a +0.5
    # term to keep the inverse exact (square).
    X_vst = np.sqrt(X)

    # --------------------------------------------------------------
    # 3.  Build the k‑NN graph on the transformed data
    # --------------------------------------------------------------
    graph = _make_graph(
        X_vst,
        knn=knn,
        n_pca=n_pca,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    if verbose:
        print("[magic_denoise] graph built – n_cells:", graph.n_nodes, "n_features:", graph.n_features)

    # --------------------------------------------------------------
    # 4.  Diffuse the transformed matrix
    # --------------------------------------------------------------
    diff_op = graph.diff_op  # sparse transition matrix (row‑stochastic)
    X_imputed_vst = _diffuse(diff_op, X_vst, t, verbose=verbose)

    # --------------------------------------------------------------
    # 5.  Inverse VST (square) → back to count‑scale (still denoised)
    # --------------------------------------------------------------
    X_imputed = np.square(X_imputed_vst)

    # --------------------------------------------------------------
    # 6.  Convex combination with the raw data (α‑shrinkage)
    # --------------------------------------------------------------
    # ``alpha`` close to 1 keeps most of the diffusion signal but still
    # protects large observed counts.
    X_combined = alpha * X_imputed + (1.0 - alpha) * X

    # --------------------------------------------------------------
    # 7.  Shrink predictions that were originally zero
    # --------------------------------------------------------------
    if zero_shrink is not None and zero_shrink < 1.0:
        zero_mask = X == 0
        # Only modify the entries that were true drop‑outs.
        X_combined[zero_mask] *= zero_shrink

    # --------------------------------------------------------------
    # 8.  Reverse library‑size normalisation (restore original totals)
    # --------------------------------------------------------------
    cell_sums = X_combined.sum(axis=1)
    # Avoid division by zero for pathological cells.
    scale_factors = libsize / np.maximum(cell_sums, 1e-12)
    denoised = X_combined * scale_factors[:, None]

    # --------------------------------------------------------------
    # 9.  Final sanity checks
    # --------------------------------------------------------------
    # Small negative numbers can arise from floating‑point noise.
    denoised[denoised < 0] = 0.0

    if verbose:
        print("[magic_denoise] finished – final sum:", denoised.sum())
    return denoised
