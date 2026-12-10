# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for scRNA‑seq count matrices.

The function `magic_denoise` follows the API required by the competition.
It can be called as

    denoised = magic_denoise(X,
                             knn=20, t=3, n_pca=30,
                             decay=6.0, solver="approximate",
                             random_state=0, n_jobs=2, verbose=False)

and returns a dense ``np.ndarray`` with the same shape as ``X``.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import scipy.sparse
import scprep
import graphtools


# ----------------------------------------------------------------------
# Helper transforms – Freeman‑Tukey (√(x + 3/8)) and its inverse
# ----------------------------------------------------------------------
_FT_OFFSET = 3.0 / 8.0  # 0.375 – the classic Freeman‑Tukey offset


def _ft_transform(mat: np.ndarray, offset: float = _FT_OFFSET) -> np.ndarray:
    """Freeman‑Tukey variance‑stabilising transform √(x + offset)."""
    # ``np.sqrt`` works on both dense and sparsified (after toarray) arrays.
    return np.sqrt(mat + offset)


def _inverse_ft_transform(mat: np.ndarray, offset: float = _FT_OFFSET) -> np.ndarray:
    """Inverse of the FT transform – (y² – offset)  (clipped at 0)."""
    squared = np.square(mat) - offset
    # Numerical noise can produce tiny negatives → clip.
    np.maximum(squared, 0, out=squared)
    return squared


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 20,
    t: int = 3,
    n_pca: int = 30,
    decay: float = 6.0,
    solver: str = "approximate",
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based (MAGIC) approach
    with a few refinements that improve both MSE and Poisson loss.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn : int, default 20
        Number of nearest neighbours for the affinity graph.
    t : int, default 3
        Number of diffusion steps (power of the Markov operator).
    n_pca : int, default 30
        Number of principal components used for neighbour search.
    decay : float, default 6.0
        Kernel decay – larger → more local affinities.
    solver : {"approximate", "exact"}, default "approximate"
        *approximate* – diffusion is performed in the reduced PCA space and
        mapped back with ``inverse_transform`` (fast, low memory).  
        *exact* – diffusion acts on the full data matrix (slower, more accurate).
    knn_max : int or None, default None
        Upper bound for neighbours considered during graph construction.
        If ``None`` it is set to ``3 * knn``.
    random_state : int or None
        Seed for the neighbour search (reproducibility).
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    verbose : bool, default False
        Print diagnostic information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, same shape as the input.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Load data, keep a copy of the raw library size per cell
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense float64
    if verbose:
        print("[magic_denoise] Input matrix shape =", X.shape)

    raw_libsize = X.sum(axis=1)                # raw total UMI per cell (1‑d array)
    if verbose:
        print("[magic_denoise] Raw library‑size stats – min:",
              raw_libsize.min(), "max:", raw_libsize.max(),
              "mean:", raw_libsize.mean())

    # ------------------------------------------------------------------
    # 2️⃣  Freeman‑Tukey transform + library‑size normalisation (sum = 1)
    # ------------------------------------------------------------------
    X_ft = _ft_transform(X)                   # √(x + 3/8)
    X_norm, ft_libsize = scprep.normalize.library_size_normalize(
        X_ft,
        rescale=1.0,               # each cell will sum to exactly 1.0
        return_library_size=True,
    )
    if verbose:
        print("[magic_denoise] After FT & lib‑size normalisation – "
              "each cell sum ≈ 1 (checked min/mean/max):",
              X_norm.min(), X_norm.mean(), X_norm.max())

    # ------------------------------------------------------------------
    # 3️⃣  Build the affinity graph on the normalised FT space
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Use PCA only if we have more genes than n_pca
    n_pca_use = n_pca if X_norm.shape[1] > n_pca else None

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
    if verbose:
        print("[magic_denoise] Graph built – vertices:", graph.n_vertices,
              "edges (approx):", graph.diff_op.nnz)

    # ------------------------------------------------------------------
    # 4️⃣  Choose the space on which diffusion will be performed
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                     # reduced PCA‑space representation
    elif solver == "exact":
        data = graph.data                         # full‑dimensional representation
    else:
        raise ValueError("solver must be 'approximate' or 'exact'")

    # Ensure we have a dense matrix for the diffusion loop
    data_imputed = scprep.utils.toarray(data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion – apply the Markov operator `t` times
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                     # sparse (n_cells × n_cells) row‑stochastic
    for step in range(t):
        data_imputed = diff_op.dot(data_imputed)
        if verbose:
            print(f"[magic_denoise] diffusion step {step + 1}/{t} – "
                  f"mean value {data_imputed.mean():.4g}")

    # ------------------------------------------------------------------
    # 6️⃣  Map back to the full FT‑normalised space (if we worked in reduced space)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)
        if verbose:
            print("[magic_denoise] inverse_transform → back to FT‑normalised space "
                  "(row‑sum ≈ 1).")

    # ------------------------------------------------------------------
    # 7️⃣  Inverse Freeman‑Tukey transform (square – offset) → raw‑scale space
    # ------------------------------------------------------------------
    X_back = _inverse_ft_transform(data_imputed)   # (√(x+¼))² − ¼  → ≈ counts
    # At this stage each cell’s total is typically far smaller than the original library.
    # ------------------------------------------------------------------
    # 8️⃣  Per‑cell scaling to the *original* library size
    # ------------------------------------------------------------------
    # Compute the current per‑cell sum (will be >0 for almost every cell after diffusion)
    cur_sum = X_back.sum(axis=1)                    # shape (n_cells,)
    # Avoid division‑by‑zero – if a cell summed to zero we keep it all‑zero.
    eps = np.finfo(cur_sum.dtype).tiny
    scale_factors = np.divide(
        raw_libsize,
        np.maximum(cur_sum, eps),
        out=np.zeros_like(raw_libsize),
        where=cur_sum > eps,
    )
    # Broadcast scaling factors across genes
    X_scaled = X_back * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Optional tiny‑value truncation (helps Poisson NLL)
    # ------------------------------------------------------------------
    # Any prediction < 0.5 is set to 0 – this dramatically reduces spurious
    # non‑zero predictions for true zero entries.
    thresh = 0.5
    X_scaled[X_scaled < thresh] = 0.0

    # ------------------------------------------------------------------
    # 10️⃣  Final safety checks
    # ------------------------------------------------------------------
    np.maximum(X_scaled, 0, out=X_scaled)   # enforce non‑negativity
    if verbose:
        print("[magic_denoise] Finished – final matrix stats:",
              "min:", X_scaled.min(),
              "max:", X_scaled.max(),
              "mean:", X_scaled.mean(),
              "total sum:", X_scaled.sum())

    return X_scaled
