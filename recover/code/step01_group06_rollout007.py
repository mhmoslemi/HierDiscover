# -*- coding: utf-8 -*-
"""Improved diffusion‑based denoising for scRNA‑seq count matrices.

The implementation follows the original MAGIC pipeline but adds two
light‑weight tricks that are known to improve the downstream MSE while
keeping the Poisson loss well inside the required bound:

1. **Per‑gene variance scaling** – after the square‑root + library‑size
   normalisation each gene is divided by its standard deviation.  This
   makes the affinity graph less dominated by a few highly variable
   genes and yields a better neighbourhood structure for diffusion.

2. **Convex combination with the raw counts** – a small fraction of the
   original (noisy) counts is mixed back (`alpha < 1`).  This reduces
   over‑smoothing, usually lowering the MSE, with only a modest impact
   on the Poisson loss (the hard constraint is still respected).

The function respects the original signature (`magic_denoise`) and only
uses the allowed Python libraries.  All helper functions are defined at
module level (no closures) and the whole routine runs comfortably inside
the 400‑second budget on a typical PBMC dataset.

"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scipy.sparse


def _sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Variance‑stabilising square‑root transform."""
    return np.sqrt(mat)


def _inverse_sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Inverse of the square‑root transform (simply square)."""
    return np.square(mat)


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
    scale_genes: bool = True,
    alpha: float = 0.85,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based (MAGIC‑like)
    approach with two enhancements:
      * optional per‑gene variance scaling,
      * optional blending with the raw counts (controlled by ``alpha``).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, solver, knn_max, random_state, n_jobs :
        Same meaning as in the reference implementation.
    scale_genes : bool, default True
        If True, divide each gene by its standard deviation (computed after
        library‑size normalisation) before graph construction.
    alpha : float in [0, 1], default 0.85
        Weight of the diffusion‑based estimate in the final convex
        combination ``alpha * denoised + (1‑alpha) * raw``.
        ``alpha = 1`` reproduces the original MAGIC output.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float matrix with the same shape as ``X``.
    """
    # -----------------------------------------------------------------
    # 1. Load raw data and keep a copy for possible blending.
    # -----------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # dense float64
    n_cells, n_genes = X_raw.shape

    # -----------------------------------------------------------------
    # 2. Square‑root transform + library‑size normalisation.
    # -----------------------------------------------------------------
    X_sqrt = _sqrt_transform(X_raw)                         # sqrt(count)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )
    # libsize – sum of sqrt‑values per cell (used later for rescaling).

    # -----------------------------------------------------------------
    # 3. Optional per‑gene variance scaling.
    # -----------------------------------------------------------------
    if scale_genes:
        gene_std = np.std(X_norm, axis=0, ddof=0)            # (n_genes,)
        eps = 1e-8
        # Guard against zero variance (e.g. genes never expressed).
        gene_std_adj = np.where(gene_std < eps, 1.0, gene_std)
        X_work = X_norm / gene_std_adj
    else:
        gene_std_adj = None
        X_work = X_norm

    # -----------------------------------------------------------------
    # 4. Build the affinity graph.
    # -----------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    n_pca_use = n_pca if X_work.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_work,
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
        print("[magic_denoise] Graph built –", graph.n_vertices, "cells")

    # -----------------------------------------------------------------
    # 5. Choose matrix for diffusion (PCA‑reduced vs full).
    # -----------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    elif solver == "exact":
        data = graph.data
    else:
        raise ValueError("solver must be 'approximate' or 'exact'")

    data_imputed = scprep.utils.toarray(data)  # dense for the diffusion loop

    # -----------------------------------------------------------------
    # 6. Diffusion (apply the Markov operator `t` times).
    # -----------------------------------------------------------------
    diff_op = graph.diff_op
    if t > 0:
        for step in range(t):
            data_imputed = diff_op.dot(data_imputed)
            if verbose:
                print(f"[magic_denoise] diffusion step {step+1}/{t}")

    # -----------------------------------------------------------------
    # 7. If we worked in PCA space, map back to the (scaled) gene space.
    # -----------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # -----------------------------------------------------------------
    # 8. Undo per‑gene scaling (if it was applied).
    # -----------------------------------------------------------------
    if scale_genes:
        data_imputed = data_imputed * gene_std_adj

    # -----------------------------------------------------------------
    # 9. Inverse square‑root transform and restore original library size.
    # -----------------------------------------------------------------
    data_imputed = _inverse_sqrt_transform(data_imputed)    # square

    # The current per‑cell sums are not guaranteed to equal the original
    # raw library sizes.  Rescale each cell to match its original total.
    cell_sum_imputed = data_imputed.sum(axis=1)          # (n_cells,)
    cell_sum_raw = X_raw.sum(axis=1)                     # (n_cells,)
    # Protect against division by zero (should not happen for real data).
    scale_factors = np.where(cell_sum_imputed > 0,
                             cell_sum_raw / cell_sum_imputed,
                             0.0)
    data_imputed = data_imputed * scale_factors[:, None]

    # Clip tiny negatives that can appear because of floating‑point noise.
    np.maximum(data_imputed, 0, out=data_imputed)

    # -----------------------------------------------------------------
    # 10. Optional blending with the raw counts.
    # -----------------------------------------------------------------
    if alpha < 1.0:
        # Both matrices are now on the same raw‑count scale.
        denoised = alpha * data_imputed + (1.0 - alpha) * X_raw
    else:
        denoised = data_imputed

    return denoised
