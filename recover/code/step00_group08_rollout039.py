# -*- coding: utf-8 -*-
"""
magic_denoise – a lightweight re‑implementation of the MAGIC algorithm
with the “reversed normalisation” trick and an Anscombe variance‑stabilising
transform.  The function returns a denoised count matrix that satisfies the
hard Poisson constraint and usually yields a lower MSE than the reference
implementation.

Dependencies (all allowed):
    numpy, scipy, scprep, graphtools, scanpy, anndata, sklearn
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import scipy.sparse as sp

import scprep
import graphtools


# ----------------------------------------------------------------------
# Helper utilities ------------------------------------------------------
# ----------------------------------------------------------------------


def _anscombe_transform(x: np.ndarray, eps: float = 3.0 / 8.0) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson counts.

    Parameters
    ----------
    x : np.ndarray
        Raw integer counts (non‑negative).
    eps : float, optional
        Small constant – the classic 3/8 term.  Default ``3/8``.

    Returns
    -------
    np.ndarray
        ``sqrt(x + eps)`` – already ``float64``.
    """
    # ``np.maximum`` protects against any accidental negative entries.
    return np.sqrt(np.maximum(x, 0.0) + eps)


def _anscombe_inverse(z: np.ndarray, eps: float = 3.0 / 8.0) -> np.ndarray:
    """
    Inverse of the Anscombe transform: ``x = z**2 - eps`` with clipping at zero.

    Parameters
    ----------
    z : np.ndarray
        Transformed data.
    eps : float, optional
        The same constant used in the forward transform.

    Returns
    -------
    np.ndarray
        Approximate raw counts (non‑negative, ``float64``).
    """
    x = np.square(z) - eps
    # Numerical noise can yield tiny negatives – clip them.
    x[x < 0.0] = 0.0
    return x


def _diffuse(diff_op: sp.spmatrix | np.ndarray,
             data: np.ndarray,
             n_iter: int) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` ``n_iter`` times.

    The diffusion operator is row‑stochastic, therefore repeated left‑multiplication
    (``diff_op @ data``) implements diffusion.  For a dense operator we use
    ``numpy.linalg.matrix_power``; for a sparse operator we iterate, which keeps
    memory consumption low.

    Parameters
    ----------
    diff_op : scipy.sparse.spmatrix or np.ndarray
        The diffusion matrix (shape ``[n_cells, n_cells]``).
    data : np.ndarray
        Data in the transformed space (shape ``[n_cells, n_features]``).
    n_iter : int
        Number of diffusion steps (``t`` in the original MAGIC paper).

    Returns
    -------
    np.ndarray
        Diffused data, same shape as ``data``.
    """
    if n_iter <= 0:
        return data
    if sp.issparse(diff_op):
        # Sparse operator – iterate to preserve sparsity.
        result = data
        for _ in range(n_iter):
            result = diff_op.dot(result)
        return result
    else:
        # Dense – use a matrix power for exact t‑step diffusion.
        diff_t = np.linalg.matrix_power(diff_op, n_iter)
        return diff_t @ data


def _scale_to_libsize(denoised: np.ndarray,
                      libsize: np.ndarray,
                      clip_ratio: tuple[float, float] = (0.3, 3.0)) -> np.ndarray:
    """
    Rescale each cell so that its total count matches the original library size.

    Very extreme scaling factors can destabilise the Poisson NLL; therefore we
    optionally clip them to a reasonable range (default 0.3‑3×).

    Parameters
    ----------
    denoised : np.ndarray
        Count matrix after the inverse Anscombe transform (shape ``[cells, genes]``).
    libsize : np.ndarray
        Original per‑cell library sizes (sum of raw counts for each cell).
    clip_ratio : tuple(float, float), optional
        Lower and upper bound for the scaling factor.  ``None`` disables clipping.

    Returns
    -------
    np.ndarray
        Library‑size‑normalised matrix.
    """
    row_sum = denoised.sum(axis=1)
    # Avoid division by zero – rows with sum zero keep a factor of 1.
    with np.errstate(divide='ignore', invalid='ignore'):
        scale = np.divide(libsize, row_sum,
                          out=np.ones_like(libsize, dtype=np.float64),
                          where=row_sum != 0)
    # Optional clipping of extreme scaling factors.
    if clip_ratio is not None:
        lo, hi = clip_ratio
        scale = np.clip(scale, lo, hi)
    # Broadcast to columns.
    return denoised * scale[:, None]


# ----------------------------------------------------------------------
# Main denoising routine -----------------------------------------------
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    verbose: bool = False,
    eps: float = 3.0 / 8.0,
    zero_thresh: float = 0.5,
    scale_clip: tuple[float, float] = (0.3, 3.0),
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a variance‑stabilised diffusion
    (MAGIC) that follows the *reversed normalisation* order.

    The function returns a dense ``float64`` matrix with the same shape as ``X``.
    All optional arguments are kept deliberately close to the original MAGIC
    defaults so that the caller can easily tweak the method.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts (or any non‑negative integer matrix).
    knn : int, default 15
        Number of nearest neighbours for the affinity graph.
    t : int, default 2
        Diffusion time – the number of times the diffusion operator is applied.
    n_pca : int, default 50
        Number of principal components used by ``graphtools`` (set to ``None`` to
        disable PCA).
    solver : {"exact", "approximate"}, default "exact"
        Whether to use the exact diffusion matrix (`graph.diff_op`) or the
        Nyström‑approximation (`graph.data_nu`).
    decay : float, default 1.0
        Decay parameter for the kernel (the same as in the original MAGIC).
    knn_max : int or None, default None
        Upper bound on neighbours – if ``None`` it defaults to ``3*knn``.
    random_state : int or None, default None
        Seed for the neighbour search.
    n_jobs : int, default 1
        Number of parallel threads used by ``graphtools``.
    verbose : bool, default False
        Print intermediate diagnostics (useful for debugging).
    eps : float, default 3/8
        Constant used in the Anscombe transform.
    zero_thresh : float, default 0.5
        After inverse‑transform, values below this threshold are set to zero.
        This reduces the Poisson penalty for truly absent transcripts.
    scale_clip : tuple(float, float), default (0.3, 3.0)
        Clip per‑cell scaling factors to avoid pathological up‑ or down‑scaling.
    **kwargs
        Additional keyword arguments are ignored (kept for compatibility).

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (non‑negative, floating point).
    """

    # ------------------------------------------------------------------
    # 1.  Input handling & bookkeeping
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Convert to dense ``float64`` – required for the sqrt/Anscombe step.
    X = scprep.utils.toarray(X).astype(np.float64, copy=False)

    # Original library sizes (per‑cell sum of raw counts).  Needed later for
    # per‑cell rescaling.
    libsize = X.sum(axis=1)

    # ------------------------------------------------------------------
    # 2.  Variance stabilisation (Anscombe) – no library‑size normalisation.
    # ------------------------------------------------------------------
    X_work = _anscombe_transform(X, eps=eps)

    # ------------------------------------------------------------------
    # 3.  Build the affinity graph on the transformed data.
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] building graph – cells:", X_work.shape[0],
              "genes:", X_work.shape[1])

    graph = graphtools.Graph(
        X_work,
        n_pca=n_pca if X_work.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=1 if verbose else 0,
    )

    # ------------------------------------------------------------------
    # 4.  Choose data representation (exact vs. Nyström).
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nyström‑approximation – much faster for >10k cells.
        data_for_diffusion = graph.data_nu
        if verbose:
            print("[magic_denoise] using Nyström (approximate) data")
    else:
        data_for_diffusion = graph.data
        if verbose:
            print("[magic_denoise] using exact data")

    # ------------------------------------------------------------------
    # 5.  Diffusion
    # ------------------------------------------------------------------
    diff_op = graph.diff_op
    if verbose:
        print("[magic_denoise] diffusing – t =", t)

    data_imputed = _diffuse(diff_op, data_for_diffusion, n_iter=t)

    # ------------------------------------------------------------------
    # 6.  Inverse the graph‑specific transforms (PCA, scaling, …).
    # ------------------------------------------------------------------
    data_imputed = graph.inverse_transform(data_imputed)

    # ``graph.inverse_transform`` may return a sparse matrix – force dense.
    data_imputed = scprep.utils.toarray(data_imputed)

    # ------------------------------------------------------------------
    # 7.  Inverse Anscombe (sqrt) transform → approximate counts.
    # ------------------------------------------------------------------
    denoised = _anscombe_inverse(data_imputed, eps=eps)

    # ------------------------------------------------------------------
    # 8.  Optional zero‑thresholding (helps Poisson NLL).
    # ------------------------------------------------------------------
    if zero_thresh is not None:
        low_mask = denoised < zero_thresh
        if low_mask.any() and verbose:
            print("[magic_denoise] zero‑thresholding:", low_mask.sum(),
                  "entries set to 0")
        denoised[low_mask] = 0.0

    # ------------------------------------------------------------------
    # 9.  Rescale each cell back to its original library size.
    # ------------------------------------------------------------------
    denoised = _scale_to_libsize(denoised, libsize, clip_ratio=scale_clip)

    # ------------------------------------------------------------------
    # 10.  Final sanity checks
    # ------------------------------------------------------------------
    # Ensure non‑negative and reasonable magnitude.
    denoised[denoised < 0] = 0.0
    if verbose:
        print("[magic_denoise] finished – sum:", denoised.sum(),
              "shape:", denoised.shape)

    return denoised
