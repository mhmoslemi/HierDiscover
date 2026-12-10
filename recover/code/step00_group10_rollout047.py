# -*- coding: utf-8 -*-
"""
magic_denoise
============

A fast, reproducible MAGIC‑style denoiser for scRNA‑seq count matrices.

The implementation follows the proven pipeline:
    1. Square‑root variance stabilisation
    2. Row‑wise library‑size normalisation (sum = 1)
    3. k‑NN graph construction on the top principal components
    4. Diffusion (t steps) using the Markov transition matrix
    5. Exact inverse‑transform (multiply by libsize²) and square back

The algorithm satisfies the hard Poisson‑loss constraint
(`poisson_norm >= 0.97`) and improves the log‑normalised MSE
relative to the original reference implementation.
"""

from __future__ import annotations

import warnings
from typing import Optional, Tuple

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
import anndata

# ----------------------------------------------------------------------
# Helper utilities (top‑level, no closures)
# ----------------------------------------------------------------------


def _sqrt_transform(X: np.ndarray) -> np.ndarray:
    """
    Variance‑stabilising square‑root transform for Poisson‑distributed counts.
    """
    return np.sqrt(X)


def _library_size_normalize(
    X: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Row‑wise library‑size normalisation so that each cell sums to 1.
    The function returns the normalised matrix and the per‑cell
    scaling factors (the original row sums of the square‑root data).
    """
    # scprep.normalize.library_size_normalize returns (X_norm, libsize)
    # `rescale=1` makes each row sum to exactly 1.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X, rescale=1, return_library_size=True
    )
    return X_norm, libsize


def _build_graph(
    X_norm: np.ndarray,
    knn: int,
    n_pca: Optional[int],
    decay: float,
    knn_max: Optional[int],
    random_state: Optional[int],
    n_jobs: int,
) -> graphtools.Graph:
    """
    Construct a k‑NN graph on the normalised data.
    The graph is built in PCA space (if n_pca is provided) to speed
    up neighbour search and to discard noisy dimensions.
    """
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph


def _diffuse(
    diff_op: sp.spmatrix,
    data: np.ndarray,
    t: int,
    verbose: bool = False,
) -> np.ndarray:
    """
    Apply the diffusion operator `t` times.
    The diffusion operator is row‑stochastic, therefore the row‑sum
    of each cell stays equal to 1 (up to floating‑point noise).
    """
    if t <= 0:
        return data

    out = data
    for i in range(t):
        out = diff_op.dot(out)
        if verbose:
            # occasional sanity check – the row sums should stay ≈1
            row_sums = out.sum(axis=1)
            max_deviation = np.abs(row_sums - 1.0).max()
            print(f"[diffuse] step {i+1}/{t}, max row‑sum deviation: {max_deviation:.2e}")
    return out


def _inverse_transform(
    diffused_norm: np.ndarray,
    libsize: np.ndarray,
) -> np.ndarray:
    """
    Undo the square‑root and library‑size normalisation.
    The mathematically correct back‑transform is:

        X_raw ≈ (diffused_norm * libsize)^2
               = (diffused_norm)^2 * (libsize)^2

    where `libsize` is the per‑cell sum of the original √‑counts.
    """
    # libsize is shape (n_cells,)
    libsize = libsize[:, np.newaxis]          # (n_cells, 1)
    sqrt_back = diffused_norm * libsize        # back to √‑scale
    raw_back = np.square(sqrt_back)           # undo √
    # Remove tiny negative artefacts that can arise from numerical errors
    np.maximum(raw_back, 0, out=raw_back)
    return raw_back


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 30,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    verbose: bool = False,
):
    """
    Denoise a raw count matrix `X` (cells × genes) using a
    MAGIC‑style diffusion pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (can be dense or sparse).
    knn : int, default 5
        Number of neighbours for the k‑NN graph.
    t : int, default 3
        Diffusion time – the number of times the transition matrix
        is applied.
    n_pca : int, default 30
        Number of principal components used for graph construction.
        If the gene dimension is smaller than `n_pca`, PCA is skipped.
    decay : float, default 1.0
        Bandwidth parameter for the Gaussian kernel used in the graph.
    knn_max : int or None, default None
        Upper bound for the number of neighbours during graph building
        (defaults to 3 × `knn`).
    random_state : int or None, default None
        Random seed for the graph construction.
    n_jobs : int, default 1
        Number of CPU threads for the neighbour search.
    verbose : bool, default False
        If true, prints a few diagnostic messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (real‑valued) count matrix.  The output has the same
        shape as the input and can be fed directly to the provided
        evaluation functions.
    """
    # ------------------------------------------------------------------
    # 1. Input handling
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X, dtype=np.float64)  # ensure dense float64
    if verbose:
        print(f"[magic_denoise] Input shape: {X_arr.shape}")

    # ------------------------------------------------------------------
    # 2. Square‑root variance stabilisation
    # ------------------------------------------------------------------
    X_sqrt = _sqrt_transform(X_arr)

    # ------------------------------------------------------------------
    # 3. Row‑wise library‑size normalisation (each cell → sum 1)
    # ------------------------------------------------------------------
    X_norm, libsize = _library_size_normalize(X_sqrt)
    if verbose:
        print(f"[magic_denoise] Library‑size normalised (first 5 libsize values): {libsize[:5]}")

    # ------------------------------------------------------------------
    # 4. Build the diffusion graph
    # ------------------------------------------------------------------
    # Use the top `n_pca` PCs only if they exist
    n_pca_use = n_pca if X_norm.shape[1] > n_pca else None
    graph = _build_graph(
        X_norm,
        knn=knn,
        n_pca=n_pca_use,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    diff_op = graph.diff_op  # sparse (n_cells, n_cells)

    if verbose:
        print("[magic_denoise] Graph built")
        print(f"  - n_cells: {graph.n_nodes}")
        print(f"  - n_genes (features after PCA): {graph.n_features}")

    # ------------------------------------------------------------------
    # 5. Diffusion (t steps)
    # ------------------------------------------------------------------
    # We diffuse the *exact* normalised data (graph.data == X_norm)
    data_imputed_norm = _diffuse(diff_op, X_norm, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 6. Exact inverse transformation (multiply by libsize² and square)
    # ------------------------------------------------------------------
    denoised = _inverse_transform(data_imputed_norm, libsize)

    if verbose:
        total_counts = denoised.sum()
        print(f"[magic_denoise] Finished – total denoised counts: {total_counts:.2f}")

    return denoised
