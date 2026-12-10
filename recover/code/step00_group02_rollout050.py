# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for single‑cell RNA‑seq counts.

Key ideas
---------

*  **Reversed normalisation** – perform diffusion on the raw (sqrt‑transformed) counts,
   only normalise *after* diffusion.
*  **Variance stabilisation** – √ transform (≈ Poisson VST) before diffusion.
*  **Post‑diffusion rescaling** – each cell is forced back to its original library size.
*  **Optional shrinkage** – a convex combination with the original counts (α) reduces
   over‑smoothing and improves MSE.
*  **Fast diffusion** – sparse diffusion operator (`graph.diff_op`) is multiplied
   iteratively (t steps).  All heavy work stays in SciPy / graphtools C‑extensions, well
   inside the 400 s budget.

The function complies with the required signature and uses only the approved
libraries (numpy, scipy, scikit‑learn, graphtools, scprep, scanpy).

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep


def _row_scale(matrix: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """
    Scale every row of ``matrix`` by the corresponding factor in ``scale``.
    ``scale`` must have shape (n_rows,).
    """
    # Using broadcasting – very fast in NumPy
    return matrix * scale[:, np.newaxis]


def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",  # “approximate” (default) or “exact”
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    alpha: float = 0.10,          # shrinkage towards the raw counts (0…1)
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw count matrix with a MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 20
        Number of nearest neighbours used to build the graph.
    t : int, default 3
        Diffusion time (number of graph multiplications).
    n_pca : int, default 50
        Dimensionality of the PCA space used to compute the graph.  If the
        number of genes is smaller than ``n_pca`` the PCA step is skipped.
    solver : {{'approximate', 'exact'}}, default 'approximate'
        ``approximate`` uses the graph’s internally normalised data
        (`graph.data_nu`) together with ``graph.inverse_transform``.
        ``exact`` works directly on the supplied matrix.
    decay : float, default 1.0
        Exponential decay of the diffusion kernel.
    knn_max : int or None, default None
        Maximum number of neighbours considered internally.  If ``None``,
        it is set to ``knn * 3`` (the value used by the original implementation).
    random_state : int, RandomState or None, default None
        Seed for the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores for the neighbour search.
    alpha : float, default 0.10
        Weight of the original raw counts in the final convex combination.
        ``0`` → pure diffusion result, ``1`` → raw counts (no denoising).
    verbose : bool, default False
        Print a few progress messages (useful for debugging).

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in the raw‑count scale, i.e. not
        library‑size normalised).  The values are floating point and can be
        directly fed to the provided ``evaluate_mse`` / ``evaluate_poisson``.
    """
    # ------------------------------------------------------------
    # 1. Basic sanity & bookkeeping
    # ------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # ``scprep.utils.toarray`` converts sparse objects to dense ``np.ndarray``.
    X = scprep.utils.toarray(X).astype(np.float64, copy=False)

    # Preserve the original matrix for the optional shrinkage step.
    X_original = X.copy()

    # Original library sizes (sum of raw counts per cell) – needed after diffusion.
    libsize = X.sum(axis=1)          # shape (n_cells,)

    # ------------------------------------------------------------
    # 2. Variance stabilising transform (VST)
    # ------------------------------------------------------------
    # Square‑root is the classic VST for Poisson distributed data.
    # Zero entries stay zero, which keeps true drop‑outs at zero after
    # the inverse transform.
    X_sqrt = np.sqrt(X)              # shape (n_cells, n_genes)

    # ------------------------------------------------------------
    # 3. Build the diffusion graph on *raw* sqrt‑counts
    # ------------------------------------------------------------
    if verbose:
        print("[magic_denoise] building graph (knn=%d, n_pca=%d)" % (knn, n_pca))

    graph = graphtools.Graph(
        X_sqrt,
        n_pca=n_pca if X_sqrt.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op          # sparse (n_cells x n_cells) transition matrix

    # ------------------------------------------------------------
    # 4. Choose the data matrix that will be diffused
    # ------------------------------------------------------------
    if solver == "approximate":
        # ``data_nu`` = graph internal normalisation (row‑wise L2 or similar)
        data = graph.data_nu
    elif solver == "exact":
        # Use the matrix we gave the graph directly.
        data = graph.data
    else:
        raise ValueError("solver must be 'approximate' or 'exact'")

    # ------------------------------------------------------------
    # 5. Diffusion (t steps)
    # ------------------------------------------------------------
    if verbose:
        print("[magic_denoise] diffusing (t=%d)" % t)

    # Sparse @ dense multiplication inside the loop is fast and memory‑efficient.
    for i in range(t):
        data = diff_op.dot(data)     # shape remains (n_cells, n_genes)

    # ------------------------------------------------------------
    # 6. Undo the internal graph normalisation (only for the
    #    approximate solver)
    # ------------------------------------------------------------
    if solver == "approximate":
        data = graph.inverse_transform(data)

    # ------------------------------------------------------------
    # 7. Inverse VST (square) → back to count‑like scale
    # ------------------------------------------------------------
    data = np.square(data)

    # ------------------------------------------------------------
    # 8. Rescale every cell back to its original library size
    # ------------------------------------------------------------
    # After diffusion the row sums have changed; we force them to the original
    # sums so that the Poisson loss (which is very sensitive to the global scale)
    # stays low.
    row_sums = data.sum(axis=1)                     # shape (n_cells,)
    # Avoid division by zero – a cell with sum zero stays zero after scaling.
    scale_factors = libsize / np.maximum(row_sums, 1e-12)
    data = _row_scale(data, scale_factors)

    # ------------------------------------------------------------
    # 9. Optional shrinkage towards the raw counts
    # ------------------------------------------------------------
    if alpha > 0.0:
        data = alpha * X_original + (1.0 - alpha) * data

    # ------------------------------------------------------------
    # 10. Return – same shape as the input
    # ------------------------------------------------------------
    if verbose:
        print("[magic_denoise] finished – shape:", data.shape)

    return data
