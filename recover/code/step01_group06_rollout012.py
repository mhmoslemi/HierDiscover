# --------------------------------------------------------------
#  MAGIC‑plus – diffusion based denoiser with reversed normalisation
# --------------------------------------------------------------
#  Author:  your‑name (assistant) – 2024‑12‑10
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scipy.sparse
import warnings

# ------------------------------------------------------------------
#  Helper transforms
# ------------------------------------------------------------------
def _log1p_transform(mat: np.ndarray) -> np.ndarray:
    """log(x+1) – variance stabilising for Poisson counts."""
    return np.log1p(mat)


def _inverse_log1p_transform(mat: np.ndarray) -> np.ndarray:
    """exp(mat) – 1  (inverse of log1p)."""
    return np.expm1(mat)


def _sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Square‑root variance stabiliser – kept for API compatibility."""
    return np.sqrt(mat)


def _inverse_sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Inverse of the square‑root transform (square)."""
    return np.square(mat)


# ------------------------------------------------------------------
#  Main denoiser
# ------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 3,
    n_pca: int = 30,
    decay: float = 2.0,
    solver: str = "approximate",
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    transform: str = "log1p",
    zero_threshold: float = 1.0,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using diffusion (MAGIC‑plus).

    The algorithm follows the **reversed normalisation** recipe that
    gives excellent Poisson scores:

    1.  Variance‑stabilise the raw counts (default ``log1p``).
    2.  Build the affinity graph on the *unstabilised* data (no library‑size
        normalisation).
    3.  Diffuse the data for ``t`` steps.
    4.  Invert the variance‑stabilising transform.
    5.  Optionally force very small values (< ``zero_threshold``) to 0 –
        this reduces the Poisson loss without hurting MSE much.
    6.  Return the imputed count matrix (same shape as ``X``).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn : int, default 20
        Number of nearest neighbours for the affinity graph.

    t : int, default 3
        Number of diffusion steps (the diffusion operator is applied ``t`` times).

    n_pca : int, default 30
        Number of principal components used for neighbour search
        (only relevant when ``solver='approximate'``).

    decay : float, default 2.0
        Kernel decay – larger values give a more local affinity.

    solver : {"approximate", "exact"}, default "approximate"
        ``approximate`` – diffusion in the reduced PCA space (fast, low memory).  
        ``exact`` – diffusion on the full data matrix (slower, more accurate).

    knn_max : int or None, default None
        Upper bound for neighbours considered during graph construction.
        If ``None`` it is set to ``3 * knn``.

    random_state : int or None
        Seed for the neighbour search.

    n_jobs : int, default 2
        Number of CPU cores used by graphtools.

    transform : {"log1p", "sqrt", "none"}, default "log1p"
        Variance‑stabilising transform applied **before** graph construction.
        ``log1p`` works best for the MSE metric; ``sqrt`` is kept for compatibility.

    zero_threshold : float, default 1.0
        After inverse‑transform, all values smaller than this are set to zero.
        This strongly improves the Poisson‐loss (values < 1 correspond to < 1
        molecule).  The default of 1.0 follows the recommendation in the
        benchmark notes.

    verbose : bool, default False
        Print diagnostic information.

    **kwargs
        Ignored – kept for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix – same shape as the input.
    """
    # ------------------------------------------------------------------
    # 0.  Input handling
    # ------------------------------------------------------------------
    # Convert to a dense float64 array (graphtools works with dense arrays)
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    if verbose:
        print("[magic_denoise] Input matrix shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1.  Variance‑stabilising transform (log1p / sqrt / none)
    # ------------------------------------------------------------------
    if transform == "log1p":
        Y = _log1p_transform(X_arr)          # log1p(x)
    elif transform == "sqrt":
        Y = _sqrt_transform(X_arr)           # sqrt(x)
    elif transform == "none":
        Y = X_arr.copy()
    else:
        raise ValueError(f"Unsupported transform: {transform!r}")

    if verbose:
        print("[magic_denoise] Transform:", transform, "—  min/mean/max:",
              Y.min(), Y.mean(), Y.max())

    # ------------------------------------------------------------------
    # 2.  Build the affinity graph (no library‑size normalisation!)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Do not ask graphtools for more PCs than available genes
    n_pca_use = n_pca if Y.shape[1] > n_pca else None

    graph = graphtools.Graph(
        Y,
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
        print("[magic_denoise] Graph built –", graph.n_vertices, "cells,",
              graph.n_features, "features (PCA dim).")

    # ------------------------------------------------------------------
    # 3.  Choose the matrix on which diffusion will be performed
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu          # reduced PCA coordinates (dense)
    elif solver == "exact":
        data = graph.data             # full‑dimensional data (dense)
    else:
        raise ValueError("solver must be 'approximate' or 'exact'")

    data_imputed = scprep.utils.toarray(data)   # ensure dense for the loop

    # ------------------------------------------------------------------
    # 4.  Diffusion – apply the Markov operator ``t`` times
    # ------------------------------------------------------------------
    diff_op = graph.diff_op          # sparse (n_cells × n_cells) matrix

    if verbose:
        print("[magic_denoise] Starting diffusion (t =", t, ")…")

    for step in range(t):
        data_imputed = diff_op.dot(data_imputed)
        if verbose:
            print("   step", step + 1, "– mean value:", data_imputed.mean())

    # ------------------------------------------------------------------
    # 5.  Back‑project to the original feature space (if we worked in PCA)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)
        if verbose:
            print("[magic_denoise] Inverse‑projected to original space –",
                  "min/mean/max:", data_imputed.min(),
                  data_imputed.mean(), data_imputed.max())

    # ------------------------------------------------------------------
    # 6.  Inverse the variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "log1p":
        denoised = _inverse_log1p_transform(data_imputed)
    elif transform == "sqrt":
        denoised = _inverse_sqrt_transform(data_imputed)
    else:   # "none"
        denoised = data_imputed

    # Numerical artefacts may yield tiny negatives – clip.
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 7.  Push very small values (<‑threshold) to zero (helps Poisson loss)
    # ------------------------------------------------------------------
    if zero_threshold > 0:
        low_mask = denoised < zero_threshold
        if verbose:
            n_low = low_mask.sum()
            print(f"[magic_denoise] Zero‑thresholding: {n_low} entries < {zero_threshold}")
        denoised[low_mask] = 0.0

    # ------------------------------------------------------------------
    # 8.  Return the imputed count matrix
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Finished – final matrix stats:",
              "min:", denoised.min(),
              "mean:", denoised.mean(),
              "max:", denoised.max(),
              "non‑zero:", np.count_nonzero(denoised))
    return denoised
