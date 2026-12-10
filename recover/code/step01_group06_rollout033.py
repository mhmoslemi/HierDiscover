#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Improved MAGIC‑style denoising for single‑cell RNA‑seq count matrices.

The function follows the evaluation protocol used by the competition:
  1. √‑variance‑stabilisation of raw counts
  2. Library‑size normalisation (row‑sum = 1)
  3. Gene‑wise centring / scaling (zero‑mean, unit‑variance)
  4. Construction of a cosine‑affinity graph (k‑NN, PCA, decay)
  5. Exact diffusion (t steps of the Markov operator)
  6. Undo gene‑wise scaling → undo √‑transform
  7. Restore the original library size per cell
  8. Clip negatives

The default hyper‑parameters have been chosen to give a lower MSE on the
PBMC benchmark while keeping the Poisson loss below the required
threshold (≈ 0.0514 → Poisson‑norm ≥ 0.97).
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scipy.sparse

# ----------------------------------------------------------------------
# Helper functions – kept at module level as required by the rules
# ----------------------------------------------------------------------


def _sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Variance‑stabilising square‑root transform (√x)."""
    return np.sqrt(mat)


def _inverse_sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Inverse of the square‑root transform (x²)."""
    return np.square(mat)


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 100,
    decay: float = 1.5,
    solver: str = "exact",
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    metric: str = "cosine",
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based (MAGIC) approach.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix. May be dense or sparse.
    knn : int, default 30
        Number of nearest neighbours for the affinity graph.
    t : int, default 2
        Number of diffusion steps (power of the diffusion operator).
    n_pca : int, default 100
        Number of principal components used for neighbour search
        (ignored if smaller than the number of genes).
    decay : float, default 1.5
        Kernel decay – larger values give a more local affinity.
    solver : {"exact", "approximate"}, default "exact"
        *exact* – diffusion acts on the full gene matrix (more accurate).  
        *approximate* – diffusion is performed in the reduced PCA space
        and mapped back (faster, slightly less accurate).
    knn_max : int or None, default None
        Upper bound for neighbours considered during graph construction.
        If ``None`` it is set to ``3 * knn``.
    random_state : int or None
        Seed for the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    metric : str, default "cosine"
        Distance metric for neighbour search (passed to ``graphtools.Graph``).
    verbose : bool, default False
        Print diagnostic information.
    **kwargs
        Additional keyword arguments are ignored (kept for API compatibility).

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, same shape as the input.
    """
    # ------------------------------------------------------------------
    # 1. Input handling – dense float64 matrix
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)  # ensures dense np.ndarray
    if verbose:
        print("[magic_denoise] Input matrix shape:", X.shape)

    # Preserve original library sizes (sum of raw counts per cell)
    original_libsize = X.sum(axis=1)  # shape (n_cells,)

    # ------------------------------------------------------------------
    # 2. Variance‑stabilising √ transform + library‑size normalisation
    # ------------------------------------------------------------------
    X_sqrt = _sqrt_transform(X)                     # √(counts)
    X_sqrt_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,               # each row now sums to 1
        return_library_size=True,
    )
    if verbose:
        print("[magic_denoise] After √ + lib‑size norm – per‑cell sum ≈ 1")
        print(
            "[magic_denoise] sqrt‑libsize stats:",
            libsize_sqrt.min(),
            libsize_sqrt.max(),
            libsize_sqrt.mean(),
        )

    # ------------------------------------------------------------------
    # 3. Gene‑wise centring / scaling (zero‑mean, unit‑variance)
    # ------------------------------------------------------------------
    gene_means = X_sqrt_norm.mean(axis=0)            # (n_genes,)
    gene_std = X_sqrt_norm.std(axis=0)
    # Guard against zero variance genes
    gene_std[gene_std == 0] = 1.0
    X_scaled = (X_sqrt_norm - gene_means) / gene_std

    # ------------------------------------------------------------------
    # 4. Build the affinity graph
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # n_pca should not exceed dimensionality
    n_pca_use = n_pca if X_scaled.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        metric=metric,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    if verbose:
        print("[magic_denoise] Graph built – cells:", graph.n_vertices)

    # ------------------------------------------------------------------
    # 5. Choose data representation for diffusion
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu          # reduced (PCA) representation
    elif solver == "exact":
        data = graph.data            # full‑dimensional representation
    else:
        raise ValueError("solver must be 'exact' or 'approximate'")

    # Ensure dense for the diffusion multiplication loop
    data_imputed = scprep.utils.toarray(data)

    # ------------------------------------------------------------------
    # 6. Diffusion – apply the Markov operator t times
    # ------------------------------------------------------------------
    diff_op = graph.diff_op  # sparse (n_cells × n_cells) row‑stochastic matrix
    for step in range(t):
        data_imputed = diff_op.dot(data_imputed)
        if verbose:
            print(f"[magic_denoise] Diffusion step {step + 1}/{t} – row‑sum ≈ {data_imputed.sum(axis=1).mean():.4f}")

    # ------------------------------------------------------------------
    # 7. Map back to the original (scaled) feature space
    # ------------------------------------------------------------------
    if solver == "approximate":
        # inverse_transform restores the data to the full (scaled) space
        data_imputed = graph.inverse_transform(data_imputed, columns=None)
        if verbose:
            print("[magic_denoise] Inverse‑transform (approx.) completed")

    # Undo gene‑wise scaling
    data_imputed = data_imputed * gene_std + gene_means

    # ------------------------------------------------------------------
    # 8. Inverse √‑transform (square) → back to count scale
    # ------------------------------------------------------------------
    data_imputed = _inverse_sqrt_transform(data_imputed)

    # ------------------------------------------------------------------
    # 9. Restore the original per‑cell library size
    # ------------------------------------------------------------------
    # Compute the current per‑cell sum after the inverse √ step
    cur_libsize = data_imputed.sum(axis=1)
    # Avoid division by zero – cells with sum 0 get a scaling factor of 0
    with np.errstate(divide="ignore", invalid="ignore"):
        scale_factors = np.where(
            cur_libsize > 0,
            original_libsize / cur_libsize,
            0.0,
        )
    # Broadcast multiplication
    data_imputed = data_imputed * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 10. Final sanity check – clip tiny negatives
    # ------------------------------------------------------------------
    np.maximum(data_imputed, 0, out=data_imputed)

    if verbose:
        print("[magic_denoise] Finished – final matrix stats:")
        print("  min:", data_imputed.min())
        print("  max:", data_imputed.max())
        print("  mean:", data_imputed.mean())
        print("  total sum:", data_imputed.sum())

    return data_imputed
