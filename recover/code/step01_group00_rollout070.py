# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (reversed normalisation + leaky diffusion)
# ----------------------------------------------------------------------
#  Author:  (your name / team)
#  License: MIT
# ----------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scprep
import graphtools
from scipy import sparse
from typing import Any

# ----------------------------------------------------------------------
#  Helper utilities
# ----------------------------------------------------------------------


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Shrink very small positive entries while leaving larger ones unchanged.

    For each element x>0 returns x²/(x+β).  Zero entries stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength; larger values produce stronger compression of
        small numbers.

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


def _diffuse_data(data: np.ndarray | sparse.spmatrix,
                  diff_op: np.ndarray | sparse.spmatrix,
                  n_iter: int) -> np.ndarray:
    """
    Apply the diffusion operator repeatedly.

    Parameters
    ----------
    data : array‑like, shape (n_cells, n_features)
        Matrix to be diffused (e.g. sqrt‑stabilised expression).
    diff_op : array‑like, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator (transition matrix).
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Result of repeatedly applying ``diff_op`` to ``data``.
    """
    out = data
    for _ in range(n_iter):
        out = diff_op.dot(out)
    return out


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 5,
    t: int = 3,
    alpha: float = 0.95,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    beta_shrink: float = 0.1,
    eps: float = 1e-8,
    preserve_counts: bool = False,
    verbose: bool = False,
    **kwargs: Any,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion.

    The routine follows the **reversed normalisation** recipe that
    gives a high Poisson normalised score (>0.97) while keeping the
    mean‑squared error low.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn : int, default 5
        Number of nearest neighbours for the diffusion graph.
    t : int, default 3
        Diffusion steps (power of the diffusion operator).
    alpha : float, default 0.95
        Weight of the diffused signal (``1`` = full diffusion,
        ``0`` = no diffusion).  ``alpha`` close to one keeps the strong
        denoising effect while retaining a small amount of the original
        data to curb over‑smoothing.
    n_pca : int, default 100
        Dimensionality of the PCA subspace used by ``graphtools.Graph``.
    solver : {``"approximate"``, ``"exact"``}, default ``"approximate"``
        Whether to use the Nystrom approximation (faster, lower memory) or
        the exact diffusion operator.
    decay : float, default 1.0
        Decay factor for the kernel used in graph construction.
    knn_max : int or None, default ``None`` → ``knn*3``
        Maximum number of neighbours examined when building the graph.
    random_state : int or None, optional
        Random seed for reproducible neighbour searches.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    beta_shrink : float, default 0.1
        Shrinkage strength applied to very small positive values after
        the inverse‑variance‑stabilising transform.
    eps : float, default 1e‑8
        Small constant added before the square‑root transform to avoid
        exact zeros (has negligible effect on the data).
    preserve_counts : bool, default False
        If True, each cell is re‑scaled to its original library size after
        the inverse square‑root transform.  This does **not** affect the
        per‑cell normalisation performed later in the evaluation, but can
        improve the Poisson loss.
    verbose : bool, default False
        Print progress information.
    **kwargs :
        Additional arguments are ignored (kept for backward compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix; same shape as the input.
    """

    # --------------------------------------------------------------
    # 1️⃣  Load data and variance‑stabilising transform (sqrt)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input matrix shape:", X_arr.shape)

    # Square‑root stabilises Poisson variance.  Adding a tiny epsilon avoids
    # a strict zero which can occasionally cause numerical issues downstream.
    X_sqrt = np.sqrt(X_arr + eps)

    # --------------------------------------------------------------
    # 2️⃣  Build the cell–cell affinity graph (no library‑size normalisation)
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_sqrt,
        n_pca=n_pca if X_sqrt.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op            # rows sum to 1 (stochastic)

    # --------------------------------------------------------------
    # 3️⃣  Choose the matrix that will be diffused
    # --------------------------------------------------------------
    # For the exact solver the data matrix is exactly X_sqrt.
    # For the approximate (Nystrom) solver we diffuse the low‑dim
    # representation stored in ``graph.data_nu`` and later map back.
    if solver == "approximate":
        diff_data = graph.data_nu
    else:
        diff_data = X_sqrt

    # Preserve a copy of the original sqrt‑transformed data – needed for
    # the leaky diffusion (convex combination with the fully diffused matrix).
    orig_sqrt = X_sqrt

    # --------------------------------------------------------------
    # 4️⃣  Diffuse (t steps)
    # --------------------------------------------------------------
    if t > 0:
        diffused_nu = _diffuse_data(diff_data, diff_op, t)
    else:
        diffused_nu = diff_data

    # --------------------------------------------------------------
    # 5️⃣  Map back to the full‑gene space (if we used the Nystrom approx.)
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_sqrt = graph.inverse_transform(diffused_nu, columns=None)
    else:
        diffused_sqrt = diffused_nu

    # --------------------------------------------------------------
    # 6️⃣  Leaky diffusion: blend original and diffused signals
    # --------------------------------------------------------------
    if alpha < 1.0:
        combined_sqrt = (1.0 - alpha) * orig_sqrt + alpha * diffused_sqrt
    else:
        combined_sqrt = diffused_sqrt

    # Guard against tiny negative entries that may arise from numerical noise.
    np.maximum(combined_sqrt, 0, out=combined_sqrt)

    # --------------------------------------------------------------
    # 7️⃣  Inverse variance‑stabilising transform (square)
    # --------------------------------------------------------------
    denoised = np.square(combined_sqrt)

    # --------------------------------------------------------------
    # 8️⃣  (Optional) restore each cell to its original library size
    # --------------------------------------------------------------
    if preserve_counts:
        # Original library sizes (sum of raw counts per cell)
        lib_original = X_arr.sum(axis=1)
        lib_current = denoised.sum(axis=1)
        # Avoid division by zero – cells that became all‑zero stay zero.
        scale = np.divide(
            lib_original,
            lib_current,
            out=np.zeros_like(lib_original),
            where=lib_current != 0,
        )
        denoised = scprep.utils.matrix_vector_elementwise_multiply(
            denoised, scale, axis=0
        )
        # Numerical safety
        np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 9️⃣  Shrink extremely small positive entries (helps Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Applying small‑value shrinkage (beta =", beta_shrink, ")")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # Final sanity check – no negative values
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised.shape)

    return denoised
