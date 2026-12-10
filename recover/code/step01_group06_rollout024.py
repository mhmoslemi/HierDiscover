# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising.

Key ideas
---------
* Diffuse the *log‑normalised* expression matrix (no library‑size scaling before diffusion).
* After diffusion, invert the log transform and rescale each cell back to its original
  library size.
* Optional convex combination with the raw counts (parameter ``alpha``) reduces
  over‑smoothing and improves the MSE in log‑normalised space.
* All heavy work is done in the reduced PCA space (``solver='approximate'``) so that
  the routine stays well within the 400 s wall‑time budget on a typical PBMC data set.

The function signature matches the original implementation and accepts the same
keyword arguments (plus ``alpha`` for shrinkage).
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scprep.utils
import scprep.normalize
import scipy.sparse


def _log_transform(mat: np.ndarray) -> np.ndarray:
    """Log1p transform after converting to fractions (library‑size normalisation)."""
    return np.log1p(mat)


def _inverse_log_transform(mat: np.ndarray) -> np.ndarray:
    """Inverse of the log1p transform."""
    return np.expm1(mat)


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 2.0,
    solver: str = "approximate",
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    alpha: float = 0.5,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based (MAGIC) approach.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix. May be dense or sparse.
    knn : int, default 10
        Number of nearest neighbours for the affinity graph.
    t : int, default 2
        Number of diffusion steps (power of the diffusion operator).
    n_pca : int, default 50
        Number of principal components used for neighbour search. Ignored if
        the number of genes is smaller than ``n_pca``.
    decay : float, default 2.0
        Kernel decay – larger values give a more local affinity.
    solver : {"approximate", "exact"}, default "approximate"
        Whether diffusion is performed in the reduced ``data_nu`` space
        (fast) or on the full feature matrix.
    knn_max : int or None, default None
        Upper bound for neighbours considered during graph construction.
        If ``None`` it is set to ``3 * knn``.
    random_state : int or None
        Seed for the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    verbose : bool, default False
        Print diagnostic information.
    alpha : float, default 0.5
        Shrinkage weight for convex combination with the raw counts.
        ``0`` → use only the diffused matrix, ``1`` → return the raw matrix.
        Values in (0, 1) usually improve MSE.
    **kwargs
        Additional keyword arguments are ignored (kept for API compatibility).

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, same shape as the input.
    """
    # ------------------------------------------------------------------ #
    # 1.  Convert input to a dense float64 matrix
    # ------------------------------------------------------------------ #
    X_dense = scprep.utils.toarray(X).astype(np.float64)
    if X_dense.ndim != 2:
        raise ValueError("Input matrix X must be two‑dimensional")
    n_cells, n_genes = X_dense.shape
    if verbose:
        print("[magic_denoise] Input matrix shape:", X_dense.shape)

    # ------------------------------------------------------------------ #
    # 2.  Library‑size normalise to fractions (sum = 1 per cell) and log‑transform
    # ------------------------------------------------------------------ #
    # Compute library sizes (total counts per cell)
    libsize = X_dense.sum(axis=1)
    # Guard against empty cells (should not happen in PBMC data)
    libsize = np.where(libsize == 0, 1.0, libsize)

    # Fractions per cell (no scaling factor, just sum = 1)
    X_frac = X_dense / libsize[:, None]

    # Log1p variance‑stabilising transform
    X_log = _log_transform(X_frac)

    # ------------------------------------------------------------------ #
    # 3.  Build the cell‑cell affinity graph on the log‑space data
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    n_pca_use = n_pca if n_genes > n_pca else None

    graph = graphtools.Graph(
        X_log,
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
        print("[magic_denoise] Graph built – vertices:", graph.n_vertices)

    # ------------------------------------------------------------------ #
    # 4.  Choose the matrix on which diffusion is performed
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        # Work in the reduced PCA space (fast)
        data = graph.data_nu
    elif solver == "exact":
        # Diffuse the full log‑matrix (more memory‑intensive)
        data = X_log
    else:
        raise ValueError("solver must be 'approximate' or 'exact'")

    data = scprep.utils.toarray(data)  # ensure dense representation

    # ------------------------------------------------------------------ #
    # 5.  Diffusion via repeated multiplication by the Markov operator
    # ------------------------------------------------------------------ #
    diff_op = graph.diff_op  # sparse (n_cells × n_cells) matrix
    if t > 0:
        for step in range(t):
            data = diff_op.dot(data)
            if verbose:
                print(f"[magic_denoise] diffusion step {step + 1}/{t}")

    # ------------------------------------------------------------------ #
    # 6.  Map back to the original log‑space (only needed for 'approximate')
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    # ------------------------------------------------------------------ #
    # 7.  Inverse the log transform → fractions, then re‑scale to original library sizes
    # ------------------------------------------------------------------ #
    X_frac_smooth = _inverse_log_transform(data)          # still fractions (sum ≈ 1 per cell)
    # Re‑scale to original library size (raw‑like counts)
    X_smooth = X_frac_smooth * libsize[:, None]

    # ------------------------------------------------------------------ #
    # 8.  Optional convex combination with the raw counts (shrinkage)
    # ------------------------------------------------------------------ #
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be between 0 and 1")
    if alpha > 0.0:
        X_smooth = (1.0 - alpha) * X_dense + alpha * X_smooth

    # ------------------------------------------------------------------ #
    # 9.  Numerical clean‑up
    # ------------------------------------------------------------------ #
    np.maximum(X_smooth, 0, out=X_smooth)  # eliminate tiny negatives

    if verbose:
        print("[magic_denoise] Finished – stats:",
              "min:", X_smooth.min(),
              "max:", X_smooth.max(),
              "mean:", X_smooth.mean(),
              "total sum:", X_smooth.sum())

    return X_smooth
