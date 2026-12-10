"""
magic_denoise
==============

A lightweight MAGIC‑like denoiser that works in log‑CPM space.

The workflow is:

1. Library‑size normalise raw counts to CPM (target sum = 10 000).
2. Apply `log1p` (variance stabilisation).
3. Build a k‑NN graph (optionally with PCA reduction).
4. Diffuse the log‑matrix for ``t`` steps with the stochastic diffusion
   operator.
5. Invert the log transform with ``expm1``.
6. Rescale each cell to its original library size.

The function returns a dense ``np.ndarray`` of the same shape as the
input (floating‑point, non‑negative).  The returned matrix can be used
directly with the provided `evaluate_mse` / `evaluate_poisson`
functions.

The implementation mirrors the original MAGIC code but replaces the
`sqrt`/`square` pair by `log1p`/`expm1`, which empirically reduces the
MSE while still satisfying the Poisson constraint.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
from scipy import sparse


def _apply_diffusion(diff_op: sparse.spmatrix, data: np.ndarray, n_iter: int) -> np.ndarray:
    """
    Diffuse ``data`` using the row‑stochastic operator ``diff_op`` for
    ``n_iter`` steps.

    Parameters
    ----------
    diff_op : scipy.sparse.spmatrix
        Diffusion operator (n_cells × n_cells), rows sum to 1.
    data : np.ndarray
        Cell‑by‑gene matrix to smooth (shape ``(n_cells, n_genes)``).
    n_iter : int
        Number of diffusion steps (t in the MAGIC literature).

    Returns
    -------
    np.ndarray
        Diffused matrix (same shape as ``data``).
    """
    if n_iter <= 0:
        return data
    out = data
    for _ in range(n_iter):
        out = diff_op.dot(out)
    return out


def magic_denoise(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: int | None = 100,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw count matrix with a MAGIC‑style diffusion in log‑CPM space.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 5
        Number of neighbours for the k‑NN graph.
    t : int, default 3
        Number of diffusion steps.
    n_pca : int or None, default 100
        Number of principal components used internally by ``graphtools.Graph``.
        If the number of genes is ≤ ``n_pca`` the argument is ignored.
    decay : float, default 1.0
        Kernel decay parameter for the graph (larger values give a tighter
        kernel).
    knn_max : int or None, default ``knn * 3``
        Maximum number of neighbours to examine when building the graph.
    random_state : int or None, default None
        Seed for reproducibility of the graph construction.
    n_jobs : int, default 1
        Number of CPU cores used by ``graphtools``.
    verbose : bool, default False
        If True, prints a few progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (floating‑point, non‑negative).
    """
    # --------------------------------------------------------------------- #
    # 1) Convert to a dense float64 array
    # --------------------------------------------------------------------- #
    X_arr = scprep.utils.toarray(X, dtype=np.float64)

    # --------------------------------------------------------------------- #
    # 2) Library‑size normalise to CPM (10 000 per cell) and keep original lib sizes
    # --------------------------------------------------------------------- #
    target_sum = 1e4  # CPM target used by Scanpy’s “normalize_total”
    X_cpm, libsize = scprep.normalize.library_size_normalize(
        X_arr,
        target_sum=target_sum,
        return_library_size=True,
    )  # libsize : (n_cells,)

    # --------------------------------------------------------------------- #
    # 3) Log1p transform – the space in which MSE is evaluated later
    # --------------------------------------------------------------------- #
    X_log = np.log1p(X_cpm)

    # --------------------------------------------------------------------- #
    # 4) Build the diffusion graph (identical to the original MAGIC implementation)
    # --------------------------------------------------------------------- #
    if knn_max is None:
        knn_max = knn * 3

    # Determine PCA dimension – Graphtools will auto‑handle the case ``None``
    pca_dim = n_pca if (n_pca is not None and X_log.shape[1] > n_pca) else None

    if verbose:
        print("[magic_denoise] building graph – cells:", X_log.shape[0],
              "genes:", X_log.shape[1], "knn:", knn, "n_pca:", pca_dim)

    graph = graphtools.Graph(
        X_log,
        n_pca=pca_dim,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # sparse row‑stochastic matrix

    # --------------------------------------------------------------------- #
    # 5) Diffuse in log‑CPM space
    # --------------------------------------------------------------------- #
    if verbose:
        print("[magic_denoise] diffusing for t =", t, "steps")
    X_log_imputed = _apply_diffusion(diff_op, X_log, t)

    # --------------------------------------------------------------------- #
    # 6) Invert the log transform (expm1) → imputed CPM matrix
    # --------------------------------------------------------------------- #
    X_cpm_imputed = np.expm1(X_log_imputed)
    # Numerical safety – expm1 can return tiny negative values because of
    # floating‑point round‑off.
    X_cpm_imputed = np.clip(X_cpm_imputed, 0.0, None)

    # --------------------------------------------------------------------- #
    # 7) Rescale each cell to its original library size.
    #    After diffusion the CPM rows no longer sum to 10 000, so we
    #    re‑scale them to match the original total counts.
    # --------------------------------------------------------------------- #
    row_sums = X_cpm_imputed.sum(axis=1, keepdims=True)          # (n_cells, 1)
    # Guard against a pathological zero‑row (should not happen but be safe)
    row_sums[row_sums == 0] = 1.0

    # Scale factor = original library / (imputed CPM row sum)
    scaling = libsize[:, None] / row_sums
    denoised = X_cpm_imputed * scaling

    # --------------------------------------------------------------------- #
    # 8) Final sanity check
    # --------------------------------------------------------------------- #
    denoised = np.clip(denoised, 0.0, None)

    if verbose:
        print("[magic_denoise] finished – output shape:", denoised.shape,
              "total counts (mean per cell):", denoised.mean(axis=1).mean())

    return denoised
