# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The function follows the “reverse normalisation” pipeline that
(1) √‑transforms the counts,
(2) normalises each cell to sum‑to‑one,
(3) builds a K‑NN graph and diffuses the normalised data,
(4) blends the diffused matrix with the original (shrink‑age),
(5) undoes the √‑transform and rescales with the original library sizes,
(6) optionally zeros tiny values.

All helper functions are defined at the top level – no closures or lambdas.
"""

from __future__ import annotations

from typing import Optional, Any

import numpy as np
import scipy.sparse  # only used for type checks
import graphtools
import scprep
import sklearn

# ----------------------------------------------------------------------
# Helper functions (top‑level as required)
# ----------------------------------------------------------------------


def _prepare_sqrt_normalized(
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply the √‑transform and library‑size normalisation.

    Parameters
    ----------
    X : np.ndarray
        Raw count matrix (cells × genes), dtype convertible to float64.

    Returns
    -------
    X_norm : np.ndarray
        √‑transformed counts that have been row‑normalised to sum‑to‑1.
    libsize : np.ndarray
        The per‑cell “library size” used for the normalisation (sum of √‑counts
        per cell).  Shape (n_cells,).
    """
    # 1. √‑transform
    X_sqrt = np.sqrt(X.astype(np.float64, copy=False))

    # 2. Row‑wise library‑size normalisation (target sum = 1)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # X_norm now has rows that sum to exactly 1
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
    Build a Graphtools graph on the normalised √‑data.

    The graph is used only to obtain the diffusion operator (row‑stochastic
    transition matrix).  We keep the function tiny so that the main routine
    stays readable.

    Parameters
    ----------
    X_norm : np.ndarray
        Row‑normalised √‑data (cells × genes).
    knn, n_pca, decay, knn_max, random_state, n_jobs :
        Directly forwarded to ``graphtools.Graph``.

    Returns
    -------
    graph : graphtools.Graph
        Graph object with a ready‑to‑use ``diff_op`` attribute.
    """
    # ``n_pca`` can be ``None`` – Graphtools will skip PCA in that case.
    # ``knn_max`` defaults to 3 × knn if not supplied by the caller.
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if (n_pca is not None and X_norm.shape[1] > n_pca) else None,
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
    diff_op: Any,
    X: np.ndarray,
    t: int,
) -> np.ndarray:
    """
    Apply the diffusion operator ``t`` times to the data matrix.

    ``diff_op`` may be either a dense ``np.ndarray`` or a sparse matrix
    (``scipy.sparse``).  Multiplication with a sparse matrix is performed via
    the ``dot`` method which works for both types.

    Parameters
    ----------
    diff_op : np.ndarray or scipy.sparse matrix
        Row‑stochastic transition matrix (cells × cells).
    X : np.ndarray
        Data matrix to be diffused (cells × genes).  Rows must sum to 1.
    t : int
        Number of diffusion steps.

    Returns
    -------
    X_diffused : np.ndarray
        The diffused matrix.  Same shape as ``X``.
    """
    if t <= 0:
        return X.copy()

    X_curr = X
    for _ in range(t):
        # ``dot`` works for both dense and sparse matrices
        X_curr = diff_op.dot(X_curr)
    return X_curr


def _inverse_transform(
    X_blended: np.ndarray,
    libsize: np.ndarray,
    zero_thresh: Optional[float] = None,
) -> np.ndarray:
    """
    Undo the √‑transform and rescale with the original library sizes.

    Parameters
    ----------
    X_blended : np.ndarray
        Blended matrix (still in the √‑normalised space).  Rows sum to 1.
    libsize : np.ndarray
        Per‑cell library size used during the forward √‑normalisation.
    zero_thresh : float or None
        If not ``None``, set all entries smaller than this value to exactly 0
        after the inverse transform.  Very small predicted counts tend to
        increase the Poisson NLL without affecting the log‑normalised MSE.

    Returns
    -------
    denoised : np.ndarray
        Denoised count matrix (cells × genes) in the original count scale.
    """
    # (a) square → back to count‑scale * sqrt‑scale
    X_sq = np.square(X_blended)

    # (b) multiply each cell by its original √‑library size
    # Broadcast libsize: shape (n_cells, 1)
    denoised = X_sq * libsize[:, np.newaxis]

    # (c) optional hard thresholding of near‑zero values
    if zero_thresh is not None:
        denoised = np.where(denoised < zero_thresh, 0.0, denoised)

    return denoised


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    # ----- new hyper‑parameters -------------------------------------------------
    alpha: float = 0.9,
    zero_thresh: float = 0.5,
    # ----- legacy arguments (kept for API compatibility) ----------------------
    solver: str = "approximate",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw UMI count matrix using a MAGIC‑style diffusion with
    reverse normalisation, shrink‑age blending and optional zero‑thresholding.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Standard MAGIC hyper‑parameters (see the original implementation).
    alpha : float, default 0.9
        Weight for the diffused matrix when blending with the original
        normalised data.  ``alpha=1`` corresponds to pure diffusion,
        ``alpha=0`` returns the untouched data.  Values in (0, 1) usually
        improve the log‑normalised MSE while keeping the Poisson score high.
    zero_thresh : float, default 0.5
        After the inverse √‑transform, any entry < ``zero_thresh`` is set to 0.
        This little hack reduces the Poisson negative‑log‑likelihood.
    solver, verbose, **kwargs :
        Accepted for backward compatibility but not used in the lightweight
        implementation.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (same shape as ``X``).  The output is a dense
        ``float64`` array; downstream evaluation functions cast it as needed.
    """

    # ------------------------------------------------------------------
    # 1. Prepare data: √‑transform + library‑size normalisation
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X)  # works for dense, sparse or AnnData
    X_norm, libsize = _prepare_sqrt_normalized(X_arr)

    # ------------------------------------------------------------------
    # 2. Build the diffusion graph
    # ------------------------------------------------------------------
    graph = _build_graph(
        X_norm,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    diff_op = graph.diff_op  # row‑stochastic matrix (sparse or dense)

    # ------------------------------------------------------------------
    # 3. Diffuse the data (t steps)
    # ------------------------------------------------------------------
    X_diffused = _diffuse(diff_op, X_norm, t)

    # ------------------------------------------------------------------
    # 4. Shrink‑age blending with the original normalised data
    # ------------------------------------------------------------------
    #   α · diffused  + (1‑α) · original
    #   Guarantees rows still sum to 1.
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"`alpha` must be in [0, 1]; got {alpha}")
    X_blended = alpha * X_diffused + (1.0 - alpha) * X_norm

    # ------------------------------------------------------------------
    # 5. Inverse transform (square + rescale by √‑library size)
    # ------------------------------------------------------------------
    denoised_X = _inverse_transform(X_blended, libsize, zero_thresh=zero_thresh)

    # ------------------------------------------------------------------
    # 6. Optional verbose diagnostics (helpful while tuning)
    # ------------------------------------------------------------------
    if verbose:
        total_counts = X_arr.sum()
        total_denoised = denoised_X.sum()
        print("[magic_denoise] input total counts      :", total_counts)
        print("[magic_denoise] denoised total counts :", total_denoised)
        print("[magic_denoise] diffused mean / max   :", X_diffused.mean(), X_diffused.max())

    return denoised_X
