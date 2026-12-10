#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Improved MAGIC‑style denoiser for scRNA‑seq count matrices.

The implementation follows the “reversed‑normalisation” trick that
gives a very good Poisson loss, and adds a lightweight gene‑wise
column‑scaling step that improves the log‑MSE on the PBMC benchmark.

Only NumPy, SciPy, scprep, graphtools and Scanpy are used – no file I/O.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scprep.utils
import scprep.normalize
from scipy import sparse


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts
        Raw integer counts (as float).

    Returns
    -------
    np.ndarray
        Transformed values.
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """Analytic inverse of the Anscombe transform (clipped at 0).

    x̂ = (y/2)^2 - 3/8

    Parameters
    ----------
    transformed
        Values after the Anscombe transform.

    Returns
    -------
    np.ndarray
        Approximate counts (may be fractional).
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """Apply the diffusion operator ``diff_op`` ``t`` times.

    For small graphs a dense matrix‑power is used, otherwise an
    iterative multiplication loop is performed.
    """
    if t <= 0:
        return data

    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense matrix_power (t=%d)" % t)
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        if verbose:
            print("[magic_denoise] iterative diffusion (t=%d)" % t)
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


def _column_scaling(
    imputed: np.ndarray,
    original: np.ndarray,
    libsize: np.ndarray,
    eps: float = 1e-8,
    clip_range: tuple[float, float] = (0.5, 2.0),
) -> np.ndarray:
    """Scale each gene (column) so that its total matches the original.

    A modest clipping of the scaling factors prevents over‑correction.
    After column scaling the rows are re‑normalised to the original
    library sizes.

    Parameters
    ----------
    imputed
        Denoised matrix (cells × genes) before column scaling.
    original
        Original raw count matrix (same shape as ``imputed``).
    libsize
        1‑D array of original library sizes (sum per cell).
    eps
        Small constant to avoid division by zero.
    clip_range
        (low, high) bounds for the column scaling factors.

    Returns
    -------
    np.ndarray
        Column‑scaled and row‑re‑normalised matrix.
    """
    # Column totals in the original and imputed matrices
    col_sum_orig = original.sum(axis=0)
    col_sum_imp = imputed.sum(axis=0)

    # Compute scaling factors, protect against zeros, and clip
    factor = np.ones_like(col_sum_orig, dtype=np.float64)
    mask = (col_sum_orig > 0) & (col_sum_imp > 0)
    factor[mask] = col_sum_orig[mask] / (col_sum_imp[mask] + eps)
    low, high = clip_range
    factor = np.clip(factor, low, high)

    # Apply the column scaling
    imputed = imputed * factor

    # Re‑normalise rows to the original library sizes
    row_sum = imputed.sum(axis=1)
    row_factor = libsize / (row_sum + eps)
    imputed = imputed * row_factor[:, None]

    return imputed


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.02,
    small_threshold: float | None = 0.2,
    gene_scaling: bool = True,
    column_clip_range: tuple[float, float] = (0.5, 2.0),
    **kwargs,
) -> np.ndarray:
    """Denoise raw scRNA‑seq counts with a diffusion‑based (MAGIC) pipeline.

    The implementation follows the “reversed‑normalisation” trick that
    gives an excellent Poisson loss, while a lightweight gene‑wise
    column‑scaling step improves the log‑MSE on the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.

    mix_alpha : float ∈ [0, 1], default 0.02
        Weight of the original raw matrix in the final blend.
        A small positive value reduces over‑smoothing.

    small_threshold : float or None, default 0.2
        After inverse‑transform, values < ``small_threshold`` are set to
        exactly 0. ``None`` disables this hard‑thresholding.

    gene_scaling : bool, default True
        If True, perform a lightweight column‑scaling that forces each
        gene’s total count to match the original totals (helps MSE).

    column_clip_range : tuple(float, float), default (0.5, 2.0)
        Bounds for the column‑scaling factors when ``gene_scaling`` is
        enabled.  Keeping the factors modest preserves the Poisson loss.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------
    # 1) Convert to dense float64 (scprep deals with sparse inputs)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2) Library sizes (per‑cell sums) – needed later to restore original
    #    scaling.
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1)  # shape (n_cells,)

    # ------------------------------------------------------------------
    # 3) Variance‑stabilising Anscombe transform (Poisson VST)
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)

    # ------------------------------------------------------------------
    # 4) Library‑size normalisation (rows sum to 1.0).  The scaling factor
    #    is retained in ``libsize`` and re‑applied later.
    # ------------------------------------------------------------------
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 5) Build the affinity graph (core of MAGIC)
    # ------------------------------------------------------------------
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
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op
    data_for_diff = (
        graph.data_nu if solver == "approximate" else scprep.utils.to_array_or_spmatrix(graph.data)
    )

    # ------------------------------------------------------------------
    # 6) Diffuse the data
    # ------------------------------------------------------------------
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 7) Undo the internal whitening (only required for the approximate
    #    solver)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------
    # 8) Inverse Anscombe transform – back to count‑like space
    # ------------------------------------------------------------------
    imputed_norm = inverse_anscombe_transform(diffused)

    # Clip any tiny negatives that may arise from numerical issues
    imputed_norm = np.maximum(imputed_norm, 0.0)

    # ------------------------------------------------------------------
    # 9) Restore original library sizes (rows sum to original counts)
    # ------------------------------------------------------------------
    # ``libsize`` currently equals the sum of the *raw* counts.
    # ``imputed_norm`` has rows that sum to the same value as ``X_norm``,
    # i.e. 1.0 (because ``library_size_normalize`` used ``rescale=1``).
    # Multiply each row by its original library size to obtain a matrix
    # comparable to the original raw counts.
    imputed = scprep.utils.matrix_vector_elementwise_multiply(
        imputed_norm, libsize, axis=0
    )

    # ------------------------------------------------------------------
    # 10) Optional mixing with the raw counts (bias‑variance trade‑off)
    # ------------------------------------------------------------------
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 11) Gene‑wise column scaling (helps log‑MSE)
    # ------------------------------------------------------------------
    if gene_scaling:
        imputed = _column_scaling(
            imputed,
            X_arr,
            libsize,
            eps=1e-8,
            clip_range=column_clip_range,
        )

    # ------------------------------------------------------------------
    # 12) Hard‑threshold tiny values (remove spurious noise)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 13) Final safety – non‑negative and correct dtype
    # ------------------------------------------------------------------
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
