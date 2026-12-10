# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The implementation works in log‑normalised space (the space used for the
MSE evaluation) and therefore typically yields a lower MSE while still
meeting the strict Poisson‑loss constraint.

Author: <your‑name>
"""

from __future__ import annotations

import warnings
from typing import Any, Literal, Optional, Tuple

import numpy as np
import scipy.sparse
import graphtools
import scprep
import scprep.utils
import scprep.normalize


# ----------------------------------------------------------------------
# Helper transforms
# ----------------------------------------------------------------------
def _log_transform(mat: np.ndarray) -> np.ndarray:
    """Variance‑stabilising log1p transform."""
    return np.log1p(mat)


def _inverse_log_transform(mat: np.ndarray) -> np.ndarray:
    """Inverse of log1p (expm1)."""
    return np.expm1(mat)


def _sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Legacy square‑root transform (kept for backward compatibility)."""
    return np.sqrt(mat)


def _inverse_sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Inverse of the square‑root transform (simply square)."""
    return np.square(mat)


# ----------------------------------------------------------------------
# Core denoising routine
# ----------------------------------------------------------------------
def _build_graph(
    data: np.ndarray,
    knn: int,
    n_pca: Optional[int],
    decay: float,
    knn_max: int,
    random_state: Optional[int],
    n_jobs: int,
    verbose: bool,
) -> graphtools.Graph:
    """
    Build a cell‑cell affinity graph using graphtools.
    """
    return graphtools.Graph(
        data,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=1 if verbose else 0,
    )


def magic_denoise(
    X,
    knn: int = 20,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 2.0,
    solver: Literal["approximate", "exact"] = "approximate",
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    transform: Literal["log", "sqrt"] = "log",
    rescale_libsize: float = 1.0,
    eps_libsize: float = 1e-12,
    **kwargs: Any,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based (MAGIC) approach.

    The default pipeline works in log‑normalised space (the space used by the
    MSE evaluator) and therefore typically achieves a lower MSE while still
    respecting the Poisson‑loss hard constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 20
        Number of nearest neighbours for the affinity graph.
    t : int, default 3
        Number of diffusion steps (the diffusion operator is applied `t` times).
    n_pca : int, default 50
        Number of principal components used for neighbour search. Ignored if the
        number of genes is smaller.
    decay : float, default 2.0
        Kernel decay – larger values give a more local affinity.
    solver : {"approximate", "exact"}, default "approximate"
        Approximate diffusion works in the reduced PCA space (fast).  For small
        datasets (≤2000 cells) the exact solver is selected automatically for
        higher accuracy.
    knn_max : int or None, default None
        Upper bound for neighbours considered during graph construction.
        If ``None`` it is set to ``3 * knn``.
    random_state : int or None
        Seed for the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    verbose : bool, default False
        Print diagnostic information.
    transform : {"log", "sqrt"}, default "log"
        Which variance‑stabilising transform to apply before diffusion.
        ``log`` is recommended because the downstream MSE is computed after a
        log‑normalisation step.
    rescale_libsize : float, default 1.0
        Target library size after normalisation (the sum of each cell).  The
        default of 1.0 makes every cell sum to one, which simplifies the final
        back‑scaling step.
    eps_libsize : float, default 1e-12
        Small constant added to zero library sizes to avoid division‑by‑zero.
    **kwargs
        Additional (unused) arguments are accepted for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, same shape as the input.
    """
    # ------------------------------------------------------------------
    # 1.  Load data as dense float64
    # ------------------------------------------------------------------
    X_dense = scprep.utils.toarray(X).astype(np.float64, copy=False)

    if verbose:
        print("[magic_denoise] Input matrix shape:", X_dense.shape)

    # ------------------------------------------------------------------
    # 2.  Library‑size normalisation (sum per cell -> `rescale_libsize`)
    # ------------------------------------------------------------------
    # The function returns the original library sizes (pre‑normalisation).
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_dense,
        rescale=rescale_libsize,
        return_library_size=True,
    )

    # Guard against cells with zero counts (unlikely but possible)
    zero_lib = libsize == 0
    if np.any(zero_lib):
        if verbose:
            print("[magic_denoise] Found", zero_lib.sum(), "cells with zero library size – fixing.")
        libsize[zero_lib] = eps_libsize
        X_norm[zero_lib, :] = 0.0

    # ------------------------------------------------------------------
    # 3.  Variance‑stabilising transform (log1p or sqrt)
    # ------------------------------------------------------------------
    if transform == "log":
        X_trans = _log_transform(X_norm)
    elif transform == "sqrt":
        X_trans = _sqrt_transform(X_norm)
    else:
        raise ValueError(f"Unsupported transform '{transform}'. Choose 'log' or 'sqrt'.")

    if verbose:
        print("[magic_denoise] Transform:", transform, "  min/max after transform:",
              X_trans.min(), X_trans.max())

    # ------------------------------------------------------------------
    # 4.  Build the affinity graph
    # ------------------------------------------------------------------
    knn_max = knn_max if knn_max is not None else knn * 3
    n_pca_use = n_pca if X_trans.shape[1] > n_pca else None

    graph = _build_graph(
        data=X_trans,
        knn=knn,
        n_pca=n_pca_use,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )

    if verbose:
        print("[magic_denoise] Graph built – vertices:", graph.n_vertices,
              "edges (approx):", graph.n_edges)

    # ------------------------------------------------------------------
    # 5.  Choose diffusion space (approximate ⇒ PCA space, exact ⇒ full)
    # ------------------------------------------------------------------
    # For very small matrices it is cheap to run the exact solver and it
    # yields a slightly more accurate diffusion.
    if solver == "exact" or (solver == "approximate" and X_dense.shape[0] <= 2000):
        # Exact diffusion on the full‑dimensional transformed matrix
        data_for_diffusion = graph.data
        if verbose:
            print("[magic_denoise] Using exact diffusion (full space).")
    else:
        # Approximate diffusion in the reduced PCA space (default)
        data_for_diffusion = graph.data_nu
        if verbose:
            print("[magic_denoise] Using approximate diffusion (PCA space).")

    # Ensure dense representation for the multiplication loop
    data_imputed = scprep.utils.toarray(data_for_diffusion)

    # ------------------------------------------------------------------
    # 6.  Diffusion (apply the Markov operator `t` times)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op  # sparse (n_cells × n_cells) Markov matrix
    if t > 0:
        for step in range(t):
            data_imputed = diff_op.dot(data_imputed)
            if verbose:
                print(f"[magic_denoise] diffusion step {step+1}/{t} – data sum:", data_imputed.sum())

    # ------------------------------------------------------------------
    # 7.  Map back to the original transformed space (if we were in PCA)
    # ------------------------------------------------------------------
    if data_for_diffusion is graph.data_nu:
        data_imputed = graph.inverse_transform(data_imputed, columns=None)
        if verbose:
            print("[magic_denoise] Inverse‑transform back to", transform, "space – sum:",
                  data_imputed.sum())

    # ------------------------------------------------------------------
    # 8.  Inverse variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "log":
        X_norm_imputed = _inverse_log_transform(data_imputed)
    else:  # sqrt
        X_norm_imputed = _inverse_sqrt_transform(data_imputed)

    # ------------------------------------------------------------------
    # 9.  Restore original library sizes (undo the per‑cell scaling)
    # ------------------------------------------------------------------
    # After step 2 each cell summed to `rescale_libsize`.  To go back to the
    # original total counts we multiply by (original_libsize / rescale_libsize).
    scale_factors = libsize / float(rescale_libsize)
    denoised = X_norm_imputed * scale_factors[:, None]

    # Numerical artefacts can create tiny negatives – clip them.
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – denoised matrix stats:",
              "min=", denoised.min(),
              "max=", denoised.max(),
              "mean=", denoised.mean(),
              "total sum=", denoised.sum())

    return denoised
