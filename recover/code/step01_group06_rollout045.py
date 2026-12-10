# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The implementation follows the original MAGIC pipeline but adds:
  * an Anscombe VST (√(x+3/8)) – better variance stabilisation,
  * a blending factor `alpha` that mixes the raw normalised matrix with the
    diffused matrix (reduces oversmoothing of zeros),
  * final scaling back to the *original* library size after the inverse VST,
    which gives a more faithful reconstruction of true counts.

The code is self‑contained, uses only the libraries allowed in the
challenge, and respects the 2‑CPU / 400 s runtime budget.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import warnings
from typing import Optional, Union

# --------------------------------------------------------------------------- #
# Helper utilities
# --------------------------------------------------------------------------- #

def _vst_transform(
    X: np.ndarray,
    method: str = "anscombe",
) -> tuple[np.ndarray, float]:
    """
    Apply a variance‑stabilising transform.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw count matrix (float64).
    method : {"sqrt", "anscombe"}
        ``"sqrt"``  →  √X
        ``"anscombe"`` → √(X + 3/8)  (Anscombe transform)

    Returns
    -------
    transformed : np.ndarray
        VST‑transformed matrix.
    eps : float
        Constant that was added inside the square‑root (0 for plain sqrt,
        3/8 for Anscombe).  It is needed for the inverse transform.
    """
    if method == "anscombe":
        eps = 3.0 / 8.0
        transformed = np.sqrt(X + eps)
    elif method == "sqrt":
        eps = 0.0
        transformed = np.sqrt(X)
    else:
        raise ValueError("transform must be 'sqrt' or 'anscombe'")
    return transformed, eps


def _inverse_vst_transform(
    Y: np.ndarray,
    method: str = "anscombe",
    eps: float = 0.0,
) -> np.ndarray:
    """
    Inverse of the VST used in ``_vst_transform``.

    Parameters
    ----------
    Y : np.ndarray
        Matrix that resulted from the VST.
    method : {"sqrt", "anscombe"}
    eps : float
        Constant used in the forward transform.

    Returns
    -------
    X_hat : np.ndarray
        Approximation of the original (non‑negative) counts.
    """
    if method == "anscombe":
        X_hat = np.square(Y) - eps
        np.maximum(X_hat, 0.0, out=X_hat)
    else:  # sqrt
        X_hat = np.square(Y)
        # sqrt never produces negative numbers, but we keep the safety net.
        np.maximum(X_hat, 0.0, out=X_hat)
    return X_hat


def _row_normalise(mat: np.ndarray) -> np.ndarray:
    """Row‑wise normalisation so that each row sums to 1 (handles empty rows)."""
    row_sum = mat.sum(axis=1, keepdims=True)
    # Replace null rows (all zeros) with 1 to avoid division‑by‑zero;
    # the resulting row stays zero after division.
    row_sum[row_sum == 0] = 1.0
    return mat / row_sum


# --------------------------------------------------------------------------- #
# Main denoising function
# --------------------------------------------------------------------------- #

def magic_denoise(
    X,
    knn: int = 20,
    t: int = 3,
    n_pca: int = 30,
    decay: float = 3.0,
    solver: str = "approximate",
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    alpha: float = 0.5,
    transform: str = "anscombe",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based approach
    (MAGIC) with a variance‑stabilising transform and optional blending.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (can be dense or sparse).

    knn : int, default 20
        Number of nearest neighbours for the affinity graph.

    t : int, default 3
        Number of diffusion steps (powers of the Markov operator).

    n_pca : int, default 30
        Number of principal components used for neighbour search.
        Ignored when ``n_genes <= n_pca``.

    decay : float, default 3.0
        Kernel decay – larger values give a more local affinity.

    solver : {"approximate", "exact"}, default "approximate"
        Determines whether the graph internally works in PCA space
        (approximate) or on the full matrix (exact).  The diffusion itself
        is always performed via the Markov matrix, so the flag only controls
        the internal representation used by :class:`graphtools.Graph`.

    knn_max : int or None
        Upper bound for neighbours considered during graph construction.
        If ``None`` it defaults to ``3 * knn``.

    random_state : int or None
        Seed for the neighbour search.

    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.

    alpha : float in [0, 1], default 0.5
        Blend factor between the original normalised matrix and the
        fully‑diffused matrix.
        ``alpha = 0`` → no diffusion (returns the untouched normalised matrix).  
        ``alpha = 1`` → pure diffusion (original MAGIC behaviour).

    transform : {"sqrt", "anscombe"}, default "anscombe"
        Variance‑stabilising transform applied before diffusion.

    verbose : bool, default False
        Print progress messages.

    **kwargs
        Unused – kept for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative float) count matrix, same shape as ``X``.
    """
    # ------------------------------------------------------------------- #
    # 0.  Basic preparation
    # ------------------------------------------------------------------- #
    # ``scprep.utils.toarray`` handles dense, sparse and dask‑like objects.
    X_dense = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input matrix shape:", X_dense.shape)

    # Original library sizes (total counts per cell).  Needed for the final
    # scaling back to the true magnitude.
    orig_libsize = X_dense.sum(axis=1)
    # Guard against empty cells – they would otherwise give division‑by‑zero.
    orig_libsize[orig_libsize == 0] = 1.0

    # ------------------------------------------------------------------- #
    # 1.  Variance‑stabilising transform
    # ------------------------------------------------------------------- #
    X_vst, eps = _vst_transform(X_dense, method=transform)

    # ------------------------------------------------------------------- #
    # 2.  Row‑wise normalisation (each cell → sum 1)
    # ------------------------------------------------------------------- #
    X_norm = _row_normalise(X_vst)

    # ------------------------------------------------------------------- #
    # 3.  Build the cell‑cell affinity graph
    # ------------------------------------------------------------------- #
    if knn_max is None:
        knn_max = knn * 3

    # ``n_pca`` must not exceed the number of features.
    n_pca_use = n_pca if X_norm.shape[1] > n_pca else None

    if verbose:
        print("[magic_denoise] Constructing graph: knn=%d, knn_max=%d, n_pca=%s"
              % (knn, knn_max, str(n_pca_use)))

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    # ``diff_op`` is a row‑stochastic sparse matrix (Markov operator).
    diff_op = graph.diff_op

    # ------------------------------------------------------------------- #
    # 4.  Diffusion
    # ------------------------------------------------------------------- #
    # Start from the normalised matrix (row‑stochastic) and apply the
    # diffusion operator ``t`` times.
    data_imp = X_norm
    for step in range(t):
        data_imp = diff_op.dot(data_imp)
        if verbose:
            print(f"[magic_denoise] diffusion step {step + 1}/{t}")

    # ------------------------------------------------------------------- #
    # 5.  Blend with the original normalised matrix (alpha controls smoothing)
    # ------------------------------------------------------------------- #
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be between 0 and 1")
    if alpha > 0.0:
        data_imp = (1.0 - alpha) * X_norm + alpha * data_imp
        if verbose:
            print("[magic_denoise] blending with alpha =", alpha)

    # ------------------------------------------------------------------- #
    # 6.  Inverse variance‑stabilising transform
    # ------------------------------------------------------------------- #
    X_inv = _inverse_vst_transform(data_imp, method=transform, eps=eps)

    # ------------------------------------------------------------------- #
    # 7.  Rescale each cell back to its *original* library size
    # ------------------------------------------------------------------- #
    # After the inverse VST each row may have an arbitrary sum.
    # We linearly rescale it so that the total count of every cell matches
    # the original total count that we stored at the very beginning.
    row_sum_post = X_inv.sum(axis=1, keepdims=True)
    row_sum_post[row_sum_post == 0] = 1.0   # avoid divide‑by‑zero
    scaling = (orig_libsize[:, None] / row_sum_post)
    denoised = X_inv * scaling

    # Numerical artefacts can produce tiny negatives – clip them.
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – stats:",
              f"min={denoised.min():.4g}",
              f"max={denoised.max():.4g}",
              f"mean={denoised.mean():.4g}",
              f"total_sum={denoised.sum():.4g}")

    return denoised
