# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoising (compatible with the competition)
# ----------------------------------------------------------------------
#  - Correct inverse‑transform (multiply by the sqrt‑library size *before*
#    squaring, i.e. restore the original count scale exactly when t=0).
#  - Optional mixing of the raw counts with the diffused result – a convex
#    combination that often lowers the MSE without harming the Poisson loss.
#  - Slightly stronger shrinkage of tiny positive entries.
#  - Automatic choice of the exact/approximate solver (exact for ≤5 k cells,
#    otherwise “approximate” to stay inside the 400 s budget).
#  - Row‑wise re‑normalisation to the original library size before returning
#    the result (important for the Poisson metric).
# ----------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scprep
import graphtools
from scipy import sparse
from typing import Any, Optional


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Shrink very small positive entries while keeping large ones virtually unchanged.

    For each x>0 the transformation is  x²/(x+β) .  Zero entries stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength; larger values compress small numbers more.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunk values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _diffuse(data: np.ndarray, diff_op: sparse.spmatrix, n_iter: int) -> np.ndarray:
    """
    Repeatedly apply the cell‑cell diffusion operator.

    Parameters
    ----------
    data : np.ndarray
        Matrix to diffuse (cells × features).
    diff_op : sparse.spmatrix
        Row‑stochastic transition matrix from ``graphtools.Graph``.
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Diffused matrix (same shape as ``data``).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    solver: Optional[str] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    beta_shrink: float = 0.05,
    mix: float = 0.6,
    verbose: bool = False,
    **kwargs: Any,
):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with a corrected inverse‑transform and optional raw‑count mixing.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn : int, default 10
        Number of nearest neighbours for the cell graph.
    t : int, default 3
        Number of diffusion steps (power of the diffusion operator).
    n_pca : int, default 50
        Dimensionality of the PCA subspace used by ``graphtools.Graph``.
        Set to ``None`` to skip PCA.
    decay : float, default 1.0
        Kernel decay used for graph construction.
    solver : {"exact", "approximate"}, optional
        If ``None`` the function chooses ``"exact"`` for ≤5 000 cells
        and ``"approximate"`` otherwise.
    knn_max : int, optional
        Maximum number of neighbours examined during graph building.
        If ``None`` the default is ``knn * 3``.
    random_state : int, optional
        Random seed for reproducible neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    beta_shrink : float, default 0.05
        Strength of the small‑value shrinkage (set to 0 to disable).
    mix : float, default 0.6
        Weight of the diffused signal in the final convex combination.
        ``mix=0`` returns the raw counts, ``mix=1`` returns the fully
        diffused matrix.
    verbose : bool, default False
        If True, prints a few progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix – same shape as the input.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert to a dense, floating‑point matrix
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # (cells, genes)

    # Keep original library sizes (total counts per cell) – needed later
    orig_libsize = X_arr.sum(axis=1)                # shape (n_cells,)

    # --------------------------------------------------------------
    # 1️⃣  Variance‑stabilising sqrt transform + library‑size normalisation
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # Normalise each cell to have sqrt‑library sum = 1  (operates in sqrt‑space)
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # Guard against cells with zero library size (should not happen in real data)
    libsize_sqrt[libsize_sqrt == 0] = 1e-12

    # --------------------------------------------------------------
    # 2️⃣  Build the cell‑cell neighbourhood graph
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Choose exact vs approximate automatically if the user did not specify
    if solver is None:
        solver = "exact" if X_arr.shape[0] <= 5000 else "approximate"

    if verbose:
        print("[magic_denoise] building graph … (cells=%d, genes=%d)" % X_norm.shape)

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
    diff_op = graph.diff_op          # row‑stochastic transition matrix

    # --------------------------------------------------------------
    # 3️⃣  Diffuse the **sqrt‑normalised** data (exactly the data we will
    #     later map back to the count space)
    # --------------------------------------------------------------
    diffused = _diffuse(X_norm, diff_op, t)

    # --------------------------------------------------------------
    # 4️⃣  Correct inverse‑transform (multiply by sqrt‑library size BEFORE squaring)
    # --------------------------------------------------------------
    # Multiply each cell by its original sqrt‑library size (broadcast)
    diffused = diffused * libsize_sqrt[:, None]   # still in sqrt‑space
    # Square to return to the original count scale (up to smoothing)
    diffused = np.square(diffused)

    # --------------------------------------------------------------
    # 5️⃣  Optional shrinkage of very small positive entries
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying shrinkage (β = %.3g)" % beta_shrink)
        diffused = _shrink_small_values(diffused, beta_shrink)

    # --------------------------------------------------------------
    # 6️⃣  Convex combination with the raw counts (helps MSE)
    # --------------------------------------------------------------
    # Ensure the raw counts are floating point for mixing
    X_float = X_arr.astype(np.float64, copy=False)
    denoised = (1.0 - mix) * X_float + mix * diffused

    # Clip any tiny negative artefacts that could appear due to numeric noise
    np.maximum(denoised, 0.0, out=denoised)

    # --------------------------------------------------------------
    # 7️⃣  Row‑wise re‑normalisation to the original library sizes
    # --------------------------------------------------------------
    # After mixing the row sums may differ from the original totals.
    row_sums = denoised.sum(axis=1)                     # shape (n_cells,)
    # Avoid division by zero – cells with sum 0 get a factor of 1 (they stay zero)
    scale = np.divide(
        orig_libsize,
        row_sums,
        out=np.ones_like(orig_libsize),
        where=row_sums > 0,
    )
    denoised = denoised * scale[:, None]

    # --------------------------------------------------------------
    # 8️⃣  Return the denoised matrix (same shape as the input)
    # --------------------------------------------------------------
    return denoised
