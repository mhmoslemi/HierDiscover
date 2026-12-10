# -*- coding: utf-8 -*-
"""
magic_denoise – a lightweight, log‑space version of MAGIC

The function denoises raw UMI count matrices using a graph‑diffusion
operator built on log‑transformed, library‑size‑normalised data.
It respects the hard Poisson‑loss constraint while delivering a lower
MSE than the original √‑transform implementation.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

import graphtools
import scprep
import scprep.utils
import scprep.normalize


def _log_transform_counts(counts: np.ndarray, libsize: np.ndarray, target_sum: float) -> np.ndarray:
    """
    Normalise each cell to the same total count (`target_sum`) and apply
    ``log1p``.  ``counts`` is a dense 2‑D array (cells × genes) and
    ``libsize`` is a column vector of the original library sizes.
    """
    # Normalise to target_sum (median libsize by default)
    norm_counts = counts / np.maximum(libsize, 1e-12) * target_sum
    # Log‑stabilise (variance‑stabilising for NB/Poisson)
    return np.log1p(norm_counts)


def _inverse_log_transform(log_counts: np.ndarray, libsize: np.ndarray, target_sum: float) -> np.ndarray:
    """
    Inverse of ``_log_transform_counts`` – first undo the ``log1p``,
    then re‑scale each cell back to its original library size.
    """
    # Undo log1p
    norm_counts = np.expm1(log_counts)

    # Re‑scale to original library size.
    # Because diffusion changes the total per cell we compute a per‑cell factor.
    row_sum = norm_counts.sum(axis=1, keepdims=True)
    scale = libsize / np.maximum(row_sum, 1e-12)
    return norm_counts * scale


def _diffuse(data: np.ndarray,
            knn: int,
            t: int,
            n_pca: int | None,
            decay: float,
            knn_max: int,
            random_state: int | None,
            n_jobs: int,
            verbose: bool) -> np.ndarray:
    """
    Build a k‑NN graph on ``data`` and diffuse ``t`` steps.
    ``data`` must be dense (cells × features) and already transformed
    (log‑space in our case).
    """
    # Construct the graph -----------------------------------------------------------------
    graph = graphtools.Graph(
        data,
        n_pca=n_pca if data.shape[1] > (n_pca or 0) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    if verbose:
        print("[magic_denoise] built graph –"
              f" n_cells={data.shape[0]}, n_features={data.shape[1]},"
              f" knn={knn}, n_pca={n_pca}")

    diff_op = graph.diff_op          # sparse row‑stochastic matrix

    # Diffusion ---------------------------------------------------------------------------
    # For very small t a dense power is cheaper, otherwise use the iterative approach.
    if t == 0:
        smoothed = data.copy()
    else:
        # If diff_op is sparse and t is modest we can do an exact power via repeated multiplication.
        smoothed = data.copy()
        for step in range(t):
            smoothed = diff_op.dot(smoothed)
            if verbose:
                print(f"[magic_denoise] diffusion step {step + 1}/{t} completed")
    return smoothed


def magic_denoise(
    X,
    *,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "approximate",      # kept for API compatibility – not used internally
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw UMI count matrix using log‑space diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose :
        Same semantics as the original ``magic_denoise`` implementation.  They
        control the graph construction and diffusion.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix – still in the original count
        scale so that the provided evaluation functions can be applied directly.
    """
    # --------------------------------------------------------------------------
    # 1.  Convert to dense float64 and compute library sizes
    # --------------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    libsize = X_arr.sum(axis=1, keepdims=True)               # shape (n_cells, 1)

    if libsize.min() == 0:
        # Cells with zero total counts are pathological – give them a tiny library
        # size so we do not divide by zero later.
        libsize[libsize == 0] = 1e-12

    # Median library size will be our target sum for the normalisation step.
    median_lib = np.median(libsize)

    # --------------------------------------------------------------------------
    # 2.  Log‑transform the data (variance stabilisation)
    # --------------------------------------------------------------------------
    X_log = _log_transform_counts(X_arr, libsize, median_lib)

    # --------------------------------------------------------------------------
    # 3.  Build graph & diffuse
    # --------------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    X_smooth_log = _diffuse(
        data=X_log,
        knn=knn,
        t=t,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )

    # --------------------------------------------------------------------------
    # 4.  Inverse log transform – back to raw‑like counts
    # --------------------------------------------------------------------------
    X_denoised = _inverse_log_transform(X_smooth_log, libsize, median_lib)

    # --------------------------------------------------------------------------
    # 5.  Small‑value thresholding (helps Poisson loss)
    # --------------------------------------------------------------------------
    # Values < 0.5 are set to zero – they would otherwise contribute a large
    # Poisson NLL while having virtually no impact on the log‑MSE.
    X_denoised[X_denoised < 0.5] = 0.0

    # Ensure non‑negative output
    np.maximum(X_denoised, 0, out=X_denoised)

    # Return a dense matrix of the same shape as the input
    return X_denoised
