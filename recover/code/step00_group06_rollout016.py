#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The function follows the exact signature required by the evaluation
framework:

    def magic_denoise(X, **kwargs) -> np.ndarray

It returns a dense array of the same shape as ``X`` containing
denoised (imputed) counts.

The implementation:
* normalises by library size,
* applies a variance‑stabilising transform (default: log1p),
* builds a diffusion graph with graphtools,
* diffuses the transformed data,
* (optionally) mixes the diffused and original signal,
* inverses the transform,
* rescales to the original library sizes.

All heavy work is done with sparse matrix multiplications, so the
routine comfortably fits into the 400 s, 2‑CPU budget for a typical
PBMC data set.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

import graphtools
import scprep
import scprep.utils


def _inverse_transform(X: np.ndarray, kind: str) -> np.ndarray:
    """Undo the variance‑stabilising transform used before diffusion."""
    if kind == "sqrt":
        return np.square(X)
    if kind == "log1p":
        # exp(x) - 1  (numerically stable for small x)
        return np.expm1(X)
    if kind == "ft":  # Freeman‑Tukey (sqrt(x)+sqrt(x+1))
        # Approximate inverse:  x ≈ (y**2 - 1) / 4
        inv = (np.square(X) - 1.0) / 4.0
        inv[inv < 0.0] = 0.0
        return inv
    raise ValueError(f"Unsupported transform kind: {kind!r}")


def _apply_transform(X: np.ndarray, kind: str) -> np.ndarray:
    """Apply the forward variance‑stabilising transform."""
    if kind == "sqrt":
        return np.sqrt(X)
    if kind == "log1p":
        return np.log1p(X)
    if kind == "ft":
        return np.sqrt(X) + np.sqrt(X + 1.0)
    raise ValueError(f"Unsupported transform kind: {kind!r}")


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    transform: str = "log1p",
    alpha: float = 0.9,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw count matrix using a MAGIC‑style diffusion operator.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : see
        ``graphtools.Graph`` documentation.
    solver : {"exact", "approximate"}
        Which version of the diffusion operator to use.
        ``exact`` (default) gives a more accurate diffusion at a modest
        computational cost for typical PBMC matrices.
    transform : {"sqrt", "log1p", "ft"}
        Forward variance‑stabilising transform applied *before* building the
        diffusion graph.
    alpha : float in [0, 1]
        Linear mixing weight between the diffused signal and the original
        (transformed) signal.  ``alpha=1`` means pure diffusion;
        lower values reduce over‑smoothing.
    verbose : bool
        Print a few diagnostic messages when True.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix, ready for the evaluation pipelines.
    """
    # -----------------------------------------------------------------
    # 1️⃣  Input handling and library‑size normalisation
    # -----------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)

    # Guard against completely empty cells – replace zero lib‑size with 1
    libsize = X_arr.sum(axis=1, keepdims=True)
    zero_lib = (libsize == 0)
    if np.any(zero_lib):
        libsize[zero_lib] = 1.0
        if verbose:
            print("[magic_denoise] warning: found cells with 0 total counts – "
                  "replaced with 1 to avoid division by zero.")

    # Normalise each cell to a total of 1 (the actual scale is irrelevant;
    # we restore the original libs at the end).
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_arr, rescale=1.0, return_library_size=True
    )  # X_norm now sums to 1 per cell, libsize = original sums

    # -----------------------------------------------------------------
    # 2️⃣  Variance stabilising transform
    # -----------------------------------------------------------------
    X_trans = _apply_transform(X_norm, transform)

    # -----------------------------------------------------------------
    # 3️⃣  Build the diffusion graph
    # -----------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_trans,
        n_pca=n_pca if X_trans.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op  # (n_cells, n_cells) sparse CSR matrix

    # Choose the data matrix that will be diffused
    if solver == "approximate":
        # Low‑rank Nyström approximation – fast but slightly less accurate
        data = graph.data_nu
    else:
        # Exact diffusion operator – preferred for best quality
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # -----------------------------------------------------------------
    # 4️⃣  Diffusion (t steps)
    # -----------------------------------------------------------------
    if t < 0:
        raise ValueError("Diffusion time 't' must be non‑negative.")
    if t == 0:
        data_imputed = data
    else:
        # For very small matrices and small t we can use a dense power,
        # which is a bit faster than repeated sparse multiplication.
        if sp.issparse(diff_op) and diff_op.shape[0] <= 2000 and t <= 3:
            diff_dense = diff_op.todense()
            diff_t = np.linalg.matrix_power(diff_dense, t)
            data_imputed = diff_t @ data
        else:
            # Iterative multiplication (sparse × dense) – the default
            data_imputed = data
            for _ in range(t):
                data_imputed = diff_op.dot(data_imputed)

    # Optional linear mixing with the original signal (helps MSE)
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in the interval [0, 1].")
    if alpha < 1.0:
        data_imputed = alpha * data_imputed + (1.0 - alpha) * data

    # -----------------------------------------------------------------
    # 5️⃣  Inverse transform & restore original library sizes
    # -----------------------------------------------------------------
    data_imputed = _inverse_transform(data_imputed, transform)

    # Clip to non‑negative (tiny negative values can appear after the
    # inverse transform because of floating‑point noise)
    data_imputed[data_imputed < 0.0] = 0.0

    # Multiply each cell by its original library size to obtain raw‑scale
    # counts.  ``axis=0`` means broadcasting over rows (cells).
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    if verbose:
        print("[magic_denoise]  final denoised matrix: shape =", denoised.shape)
        print("[magic_denoise]  total counts (sum) =", denoised.sum())

    return denoised
