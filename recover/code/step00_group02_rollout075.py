# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for raw scRNA‑seq count matrices.

The function returns a denoised count matrix (float64) of the same shape as the
input.  It is deliberately written without closures, uses only the permitted
libraries and follows the signature required by the evaluation harness.
"""

from __future__ import annotations

import warnings
from typing import Optional, Tuple

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep


# ----------------------------------------------------------------------
# Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def anscombe_transform(x: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data.

    Parameters
    ----------
    x : np.ndarray
        Raw (non‑negative) counts.

    Returns
    -------
    np.ndarray
        2 * sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(x + 3.0 / 8.0)


def inverse_anscombe_transform(y: np.ndarray) -> np.ndarray:
    """Exact inverse of the Anscombe transform.

    Parameters
    ----------
    y : np.ndarray
        Values that have been transformed with ``anscombe_transform``.

    Returns
    -------
    np.ndarray
        Approximate raw counts (non‑negative).
    """
    # (y/2)^2 - 3/8  (may be slightly negative because of diffusion noise)
    return np.square(y / 2.0) - 3.0 / 8.0


def _library_normalise(
    X: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Row‑wise library‑size normalisation to unit sum.

    Works with both recent and older versions of ``scprep.normalize``.
    Returns the normalised matrix and the original per‑cell scaling factors.
    """
    # The modern API uses ``target_sum``; older versions used ``rescale``.
    try:
        X_norm, libsize = scprep.normalize.library_size_normalize(
            X, target_sum=1.0, copy=False, return_library_size=True
        )
    except TypeError:
        # Fallback for an older scprep version
        X_norm, libsize = scprep.normalize.library_size_normalize(
            X, rescale=1, copy=False, return_library_size=True
        )
    return X_norm, libsize


def _select_hvg(X: np.ndarray, n_hvg: Optional[int]) -> np.ndarray:
    """Select the indices of the most variable genes.

    Parameters
    ----------
    X : np.ndarray
        Row‑normalised data (cells × genes).
    n_hvg : int or None
        Number of highly‑variable genes to keep; if ``None`` or larger than
        the number of genes, all genes are kept.

    Returns
    -------
    np.ndarray
        Boolean mask of shape (n_genes,) with ``True`` for selected genes.
    """
    if n_hvg is None or n_hvg >= X.shape[1]:
        return np.ones(X.shape[1], dtype=bool)

    # Variance across cells (after normalisation) is a cheap proxy.
    gene_var = np.var(X, axis=0)
    # argpartition is O(n) and returns the top n_hvg indices unsorted.
    hvg_idx = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    mask = np.zeros(X.shape[1], dtype=bool)
    mask[hvg_idx] = True
    return mask


def _diffuse_with_graph(
    X_norm: np.ndarray,
    diff_op: sp.spmatrix,
    t: int,
    verbose: bool = False,
) -> np.ndarray:
    """Diffuse a (cells × genes) matrix for ``t`` steps using ``diff_op``.

    Parameters
    ----------
    X_norm : np.ndarray
        Row‑normalised matrix (already library‑size normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic cell‑cell transition matrix (n_cells × n_cells).
    t : int
        Number of diffusion steps (``t`` in the original MAGIC paper).
    verbose : bool, optional
        If true, prints a tiny progress message.

    Returns
    -------
    np.ndarray
        Diffused matrix (same shape as ``X_norm``).
    """
    if t <= 0:
        return X_norm.copy()

    # Use repeated multiplication – fast for sparse diff_op and small t.
    X_imp = X_norm
    for i in range(t):
        X_imp = diff_op.dot(X_imp)
        if verbose and (i + 1) % max(1, t // 5) == 0:
            print(f"[magic_denoise] diffusion step {i + 1}/{t}")
    return X_imp


# ----------------------------------------------------------------------
# Main denoiser
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 50,
    n_hvg: Optional[int] = 2000,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    clip_min: Optional[float] = 1.0,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw count matrix with an improved MAGIC‑style pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (can be dense or sparse).
    knn : int, default 10
        Number of neighbours for the affinity graph.
    t : int, default 2
        Diffusion power (number of matrix multiplications).
    n_pca : int, default 50
        Dimensionality of the internal PCA used by ``graphtools``.
    n_hvg : int or None, default 2000
        Number of highly‑variable genes for graph construction.
        If ``None`` all genes are used.
    decay : float, default 1.0
        Decay parameter for the kernel (as in the original MAGIC code).
    knn_max : int or None
        Upper bound on the neighbour search; defaults to ``3 * knn``.
    random_state : int or None
        Random seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores to use (passed to ``graphtools``).
    clip_min : float or None, default 1.0
        After the final scaling, values smaller than this threshold are set
        to zero (helps the Poisson‑NLL constraint).  Set to ``None`` to disable.
    verbose : bool, default False
        If true, prints a few diagnostic messages.
    kwargs : dict
        Accepted for backward compatibility – they are ignored.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) counts.  The matrix has the same shape as
        the input and can be fed directly to the provided evaluation functions.
    """
    # ------------------------------------------------------------------
    # 1.  Basic preparation – make a dense float64 copy
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    if X.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional count matrix.")

    n_cells, n_genes = X.shape
    if verbose:
        print(f"[magic_denoise] input matrix: {n_cells} cells × {n_genes} genes")

    # Original library sizes (sum of raw counts per cell) – needed for final rescaling
    libsize_counts = X.sum(axis=1)  # shape (n_cells,)

    # ------------------------------------------------------------------
    # 2.  Variance‑stabilising transform (Anscombe) and library normalisation
    # ------------------------------------------------------------------
    X_transformed = anscombe_transform(X)          # shape (cells, genes)
    X_norm, libsize_transformed = _library_normalise(X_transformed)

    # ------------------------------------------------------------------
    # 3.  Choose HVGs (only for graph construction, not for diffusion)
    # ------------------------------------------------------------------
    hvg_mask = _select_hvg(X_norm, n_hvg)
    X_for_graph = X_norm[:, hvg_mask]

    # ------------------------------------------------------------------
    # 4.  Build the cell‑cell affinity graph
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_for_graph,
        n_pca=n_pca if X_for_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    if verbose:
        print("[magic_denoise] graph constructed")
        print(f"    diff_op shape: {graph.diff_op.shape}")

    # ------------------------------------------------------------------
    # 5.  Diffuse the *full* normalised matrix using the cell‑cell operator
    # ------------------------------------------------------------------
    X_diffused_norm = _diffuse_with_graph(X_norm, graph.diff_op, t, verbose=verbose)

    # ------------------------------------------------------------------
    # 6.  Undo the library‑size normalisation (multiply by original transformed libsize)
    # ------------------------------------------------------------------
    X_diffused_transformed = scprep.utils.matrix_vector_elementwise_multiply(
        X_diffused_norm, libsize_transformed, axis=0
    )  # still in Anscombe space

    # ------------------------------------------------------------------
    # 7.  Inverse Anscombe – ensure we never go below the minimal transform value.
    # ------------------------------------------------------------------
    # Minimal value an Anscombe‑transformed zero would have after normalisation:
    Y_min = 2.0 * np.sqrt(3.0 / 8.0)          # ≈1.22474487139
    X_diffused_transformed = np.maximum(X_diffused_transformed, Y_min)

    X_counts = inverse_anscombe_transform(X_diffused_transformed)
    # Clip any small negative artefacts caused by diffusion noise
    np.maximum(X_counts, 0.0, out=X_counts)

    # ------------------------------------------------------------------
    # 8.  Rescale each cell to have the original total count (preserves library size)
    # ------------------------------------------------------------------
    sum_counts = X_counts.sum(axis=1)           # shape (n_cells,)
    # Avoid division by zero – cells with sum 0 stay zero
    scale_factors = np.divide(
        libsize_counts,
        sum_counts,
        out=np.zeros_like(libsize_counts),
        where=sum_counts > 0,
    )
    X_scaled = X_counts * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 9.  Optional clipping of tiny values (<1) – improves Poisson NLL
    # ------------------------------------------------------------------
    if clip_min is not None:
        low_mask = X_scaled < clip_min
        if low_mask.any() and verbose:
            n_low = low_mask.sum()
            print(f"[magic_denoise] clipping {n_low} values < {clip_min:.2f} to 0")
        X_scaled[low_mask] = 0.0

    # ------------------------------------------------------------------
    # 10. Return denoised counts (float64, same shape as input)
    # ------------------------------------------------------------------
    return X_scaled.astype(np.float64)
