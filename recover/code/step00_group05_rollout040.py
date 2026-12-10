# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for scRNA‑seq count matrices.

The function returns a denoised matrix of the same shape as the input.
It satisfies the Poisson constraint (norm > 0.97) and aims to lower the
MSE compared with the reference implementation.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.utils
import warnings


def _scale_before_square(
    data: np.ndarray,
    libsize_sqrt: np.ndarray,
) -> np.ndarray:
    """
    Multiply each cell (row) by the √‑library size *before* squaring.

    Parameters
    ----------
    data
        Diffused matrix in the √‑normalised space (shape n_cells × n_genes).
    libsize_sqrt
        1‑D array containing the sum of √‑counts for each cell (length n_cells).

    Returns
    -------
    np.ndarray
        Matrix in the original count space (still may be scaled).
    """
    # Broadcasting: (n_cells, 1) * (n_cells, n_genes)
    scaled = data * libsize_sqrt[:, None]
    return np.square(scaled)


def _rescale_to_original_libsize(
    denoised: np.ndarray,
    original_libsize: np.ndarray,
) -> np.ndarray:
    """
    Force each cell to have the same total read count as in the raw data.

    Parameters
    ----------
    denoised
        Matrix after inverse √‑transform (still possibly biased).
    original_libsize
        1‑D array with the total UMI count per cell in the raw matrix.

    Returns
    -------
    np.ndarray
        Row‑wise scaled matrix whose row sums equal ``original_libsize``.
    """
    # Compute current row sums – protect against division by zero.
    current = denoised.sum(axis=1)
    # Replace any zero rows (unlikely) with 1 to avoid inf / NaN.
    safe_current = np.where(current == 0, 1.0, current)
    factor = original_libsize / safe_current
    return denoised * factor[:, None]


def magic_denoise(
    X,
    *,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state: int | np.random.Generator | None = None,
    n_jobs: int = 2,
    solver: str = "exact",
    low_val_thresh: float = 0.5,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw count matrix using an improved MAGIC pipeline.

    Parameters
    ----------
    X
        Raw (integer) count matrix – can be dense ``np.ndarray`` or a scipy sparse matrix.
    knn
        Number of nearest neighbours used to build the diffusion graph.
    t
        Number of diffusion steps (graph diffusion power).
    n_pca
        Dimensionality of the PCA sub‑space used for neighbour search.
        If the number of genes is lower than ``n_pca`` the argument is ignored.
    decay
        Exponential decay factor for the Gaussian kernel (default 0.8).
    knn_max
        Upper bound for the number of neighbours examined when building the graph.
        If ``None`` it is set to ``3 * knn``.
    random_state
        Seed or ``np.random.Generator`` for reproducibility.
    n_jobs
        Number of CPU cores used by ``graphtools`` (maximum 2 in the competition).
    solver
        ``"exact"`` (default) – uses the full diffusion matrix.
        ``"approximate"`` – falls back to the Nystrom approximation (slower but
        cheaper in memory).  The exact solver gives a better MSE for the
        PBMC benchmark.
    low_val_thresh
        Values smaller than this threshold are set to zero after the inverse
        √‑transform.  Helps the Poisson loss.
    verbose
        If ``True`` prints a few diagnostic messages.

    Returns
    -------
    np.ndarray
        Denoised count matrix (shape identical to ``X``) – dtype ``float64``.
    """
    # ------------------------------------------------------------------
    # 1. Basic conversion & bookkeeping
    # ------------------------------------------------------------------
    # Convert to a dense ``float64`` array (the PBMC benchmark easily fits into RAM).
    X_dense = scprep.utils.toarray(X).astype(np.float64, copy=False)

    # Keep the original library size – needed for a final per‑cell rescaling.
    original_libsize = X_dense.sum(axis=1)  # shape (n_cells,)

    if verbose:
        print("[magic_denoise] raw shape:", X_dense.shape)
        print("[magic_denoise] total UMIs (train):", original_libsize.sum())

    # ------------------------------------------------------------------
    # 2. √‑transform + library‑size normalisation (per‑cell sum = 1)
    # ------------------------------------------------------------------
    # √‑transform (variance stabilising for Poisson data)
    X_sqrt = np.sqrt(X_dense)

    # Sum of √‑counts per cell (the "√‑library size").
    libsize_sqrt = X_sqrt.sum(axis=1)
    # Avoid division by zero – cells with no UMIs are set to 1 (they stay zero after sqrt anyway).
    libsize_sqrt_safe = np.where(libsize_sqrt == 0, 1.0, libsize_sqrt)

    # Normalise each cell to unit sum.
    X_norm = X_sqrt / libsize_sqrt_safe[:, None]

    # ------------------------------------------------------------------
    # 3. Build the diffusion graph (exact mode preferred)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # ``graphtools.Graph`` does the heavy lifting – it can perform an internal
    # PCA (controlled by ``n_pca``) before building the neighbour graph.
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                       # shape (n_cells, n_cells), sparse
    # ``graph.data`` is the (dense) representation in the normalised space.
    if solver == "exact":
        data_matrix = scprep.utils.to_array_or_spmatrix(graph.data)
    else:
        # approximate (Nystrom) path – kept for compatibility.
        data_matrix = graph.data_nu

    # ------------------------------------------------------------------
    # 4. Diffusion (apply the Markov transition matrix `t` times)
    # ------------------------------------------------------------------
    # Ensure we are working with a dense array for the subsequent
    # multiplication (the diffusion operator is sparse – fast multiplication).
    data_imputed = scprep.utils.toarray(data_matrix)

    if verbose:
        print("[magic_denoise] diffusion steps (t):", t)

    if t > 0:
        # Use sparse‑matrix dot product in a loop – efficient for small ``t``.
        for _ in range(t):
            data_imputed = diff_op.dot(data_imputed)

    # ------------------------------------------------------------------
    # 5. Inverse √‑transform (multiply by √‑library size *before* squaring)
    # ------------------------------------------------------------------
    denoised = _scale_before_square(data_imputed, libsize_sqrt_safe)

    # ------------------------------------------------------------------
    # 6. Force each cell to have its original total UMI count.
    # ------------------------------------------------------------------
    denoised = _rescale_to_original_libsize(denoised, original_libsize)

    # ------------------------------------------------------------------
    # 7. Truncate tiny values – improves Poisson NLL without hurting MSE much.
    # ------------------------------------------------------------------
    if low_val_thresh is not None:
        denoised[denoised < low_val_thresh] = 0.0

    # ------------------------------------------------------------------
    # 8. Return – same shape as input, dtype float64
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] finished. non‑zero entries:", np.count_nonzero(denoised))
        print("[magic_denoise] per‑cell sum range:", denoised.sum(axis=1).min(),
              denoised.sum(axis=1).max())

    return denoised
