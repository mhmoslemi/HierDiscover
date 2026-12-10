# -*- coding: utf-8 -*-
"""
magic_denoise
~~~~~~~~~~~~~

An improved diffusion‑based denoising routine for single‑cell RNA‑seq count
matrices.  The method follows the ideas that gave the best Poisson loss in
the reference implementation:

*  Perform variance‑stabilising transformation **before** any library‑size
   normalisation (reversed normalisation order).
*  Use the Anscombe transform (sqrt(x + 3/8)) – a more accurate
   variance‑stabiliser for Poisson data, especially for low counts.
*  Diffuse the transformed data on an affinity graph built from the raw
   transformed matrix (no library‑size scaling beforehand).
*  After diffusion, invert the Anscombe transform and restore each cell’s
   original library size.
*  Optional parameters allow a trade‑off between speed (``solver='approximate'``)
   and accuracy (``solver='exact'``) as in the original MAGIC code.

The function returns a dense ``np.ndarray`` with the same shape as the input
(count matrix).  It works with both dense and sparse inputs and respects the
2‑CPU time budget.

Author:  OpenAI – computational‑biology assistant
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scipy.sparse as sp

# --------------------------------------------------------------------------- #
# Helper transformation functions (Anscombe variance‑stabilising)
# --------------------------------------------------------------------------- #
def _anscombe_transform(mat: np.ndarray) -> np.ndarray:
    """Anscombe transform  √(x + 3/8).  Works element‑wise on a dense array."""
    return np.sqrt(mat + 3.0 / 8.0)


def _inverse_anscombe_transform(mat: np.ndarray) -> np.ndarray:
    """Inverse Anscombe: (y² – 3/8).  Negative values are clipped to 0."""
    out = np.square(mat) - 3.0 / 8.0
    # Clip small negative numbers caused by numerical noise
    np.maximum(out, 0.0, out=out)
    return out


# --------------------------------------------------------------------------- #
# Main denoising routine
# --------------------------------------------------------------------------- #
def magic_denoise(
    X,
    knn: int = 10,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 2.0,
    solver: str = "approximate",
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based approach
    (MAGIC) with a reversed normalisation order and the Anscombe variance‑
    stabilising transform.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn : int, default 10
        Number of nearest neighbours for the affinity graph.
    t : int, default 3
        Number of diffusion steps (power of the diffusion operator).
    n_pca : int, default 50
        Number of principal components used for neighbour search.
        Ignored when the number of genes < ``n_pca``.
    decay : float, default 2.0
        Kernel decay – larger values give a more local affinity.
    solver : {"approximate", "exact"}, default "approximate"
        *approximate* – diffusion is performed in the reduced ``data_nu`` space
        (fast, low memory).  
        *exact* – diffusion operates on the full transformed matrix.
    knn_max : int or None, default None
        Upper bound for neighbours considered during graph construction.
        If ``None`` it is set to ``3 * knn``.
    random_state : int or None
        Seed for neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    verbose : bool, default False
        Print diagnostic information.
    **kwargs
        Ignored – kept for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, same shape as the input.
    """
    # ------------------------------------------------------------------ #
    # 1.  Load data, keep original library sizes
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X).astype(np.float64)   # dense float64 representation
    if verbose:
        print("[magic_denoise] Input matrix shape:", X_arr.shape)

    # Original library size per cell (used for the final rescaling)
    libsize_orig = X_arr.sum(axis=1)
    # Guard against completely empty cells (should not happen for PBMC)
    libsize_orig = np.where(libsize_orig == 0, 1.0, libsize_orig)

    # ------------------------------------------------------------------ #
    # 2.  Variance‑stabilising transform (Anscombe) – **no** library normalisation
    # ------------------------------------------------------------------ #
    X_trans = _anscombe_transform(X_arr)

    # ------------------------------------------------------------------ #
    # 3.  Build the affinity graph on the transformed data
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    # n_pca cannot exceed the number of features
    n_pca_use = n_pca if X_trans.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_trans,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    if verbose:
        print("[magic_denoise] Graph built – cells:", graph.n_vertices)

    # ------------------------------------------------------------------ #
    # 4.  Choose matrix for diffusion (approximate = PCA space)
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data = graph.data_nu                     # shape (n_cells, n_pca)
    elif solver == "exact":
        data = X_trans                           # full transformed matrix
    else:
        raise ValueError("solver must be 'approximate' or 'exact'")

    # Ensure dense format for multiplication with the Markov operator.
    data_imputed = scprep.utils.toarray(data)

    # ------------------------------------------------------------------ #
    # 5.  Diffusion – apply the Markov operator t times
    # ------------------------------------------------------------------ #
    diff_op = graph.diff_op                     # sparse (n_cells × n_cells) row‑stochastic

    if t < 0:
        raise ValueError("t (diffusion steps) must be non‑negative")
    if t > 0:
        for step in range(t):
            data_imputed = diff_op.dot(data_imputed)
            if verbose:
                print(f"[magic_denoise] Diffusion step {step+1}/{t} – mean value:",
                      data_imputed.mean())

    # ------------------------------------------------------------------ #
    # 6.  Map back to the original transformed space (if we used PCA)
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        # Inverse transform from PCA‑space back to the (Anscombe‑transformed) gene space
        data_imputed = graph.inverse_transform(data_imputed, columns=None)
        if verbose:
            print("[magic_denoise] Inverse transform – back to Anscombe space, mean:",
                  data_imputed.mean())

    # ------------------------------------------------------------------ #
    # 7.  Invert the Anscombe transform
    # ------------------------------------------------------------------ #
    X_imputed = _inverse_anscombe_transform(data_imputed)

    # ------------------------------------------------------------------ #
    # 8.  Restore original library sizes (cell‑wise scaling)
    # ------------------------------------------------------------------ #
    # Current library size after inverse transform
    libsize_imputed = X_imputed.sum(axis=1)
    # Avoid division by zero – keep scaling factor zero if imputed size is zero
    scale_factor = np.divide(
        libsize_orig,
        libsize_imputed,
        out=np.zeros_like(libsize_orig),
        where=libsize_imputed != 0,
    )
    # Element‑wise multiplication of each cell (row) by its factor
    X_scaled = scprep.utils.matrix_vector_elementwise_multiply(
        X_imputed,
        scale_factor,
        axis=0,
    )
    # Numerical noise may introduce tiny negatives
    np.maximum(X_scaled, 0.0, out=X_scaled)

    if verbose:
        print("[magic_denoise] Finished – final matrix stats:",
              X_scaled.min(), X_scaled.max(), X_scaled.mean(),
              "total sum:", X_scaled.sum())

    return X_scaled
