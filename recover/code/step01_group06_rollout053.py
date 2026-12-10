# -*- coding: utf-8 -*-
"""
magic_denoise – an improved diffusion‑based denoiser for scRNA‑seq counts.

The implementation follows the ideas that worked best in the original
benchmark:
* variance‑stabilising √‑transform,
* library‑size normalisation **before** diffusion (the “reversed” order),
* a modest amount of smoothing (t > 1) on a k‑NN graph built in PCA space,
* per‑cell rescaling to the original library size,
* optional gene filtering to remove very low‑information features,
* a shrinkage step that mixes the smoothed matrix with the raw counts
  (parameter ``alpha``).

The code uses only the allowed libraries and runs comfortably inside the
400 s budget on a typical PBMC data set.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse
import graphtools
import scprep
import scprep.normalize
import scprep.utils


# --------------------------------------------------------------------------- #
# Helper functions (top‑level, no closures)
# --------------------------------------------------------------------------- #
def _sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Variance‑stabilising square‑root transform."""
    return np.sqrt(mat)


def _inverse_sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Inverse of the square‑root transform (square)."""
    return np.square(mat)


def _select_genes(
    X: np.ndarray | scipy.sparse.spmatrix,
    min_cell_frac: float = 0.01,
) -> np.ndarray:
    """
    Return a boolean mask that keeps genes expressed in at least
    ``min_cell_frac`` of cells.

    Parameters
    ----------
    X : array‑like (cells × genes)
        Raw count matrix (dense or sparse).
    min_cell_frac : float, default 0.01
        Minimum fraction of cells a gene must be non‑zero in.

    Returns
    -------
    mask : np.ndarray of bool, shape (n_genes,)
    """
    n_cells = X.shape[0]
    min_cells = max(1, int(np.ceil(min_cell_frac * n_cells)))
    if scipy.sparse.issparse(X):
        # number of non‑zero entries per column
        nnz_per_gene = np.diff(X.tocsr().indptr)
        mask = nnz_per_gene >= min_cells
    else:
        mask = (X > 0).sum(axis=0) >= min_cells
    return mask


# --------------------------------------------------------------------------- #
# Main denoising routine
# --------------------------------------------------------------------------- #
def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 100,
    decay: float = 2.0,
    solver: str = "approximate",
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    min_gene_cells_frac: float = 0.01,
    alpha: float = 0.7,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based (MAGIC)
    approach with a few practical enhancements.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 15
        Number of nearest neighbours for the affinity graph.
    t : int, default 3
        Number of diffusion steps (powers of the diffusion operator).
    n_pca : int, default 100
        Number of principal components used for neighbour search.
        Ignored if the number of selected genes is smaller.
    decay : float, default 2.0
        Kernel decay – larger values give a more local affinity.
    solver : {"approximate", "exact"}, default "approximate"
        *approximate* – diffusion in the reduced PCA space (fast).  
        *exact* – diffusion on the full matrix (slower, more memory‑intensive).
    knn_max : int or None, default None
        Upper bound for neighbours considered during graph construction.
        If ``None`` it is set to ``3 * knn``.
    random_state : int or None
        Seed for the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    verbose : bool, default False
        If True, prints progress information.
    min_gene_cells_frac : float, default 0.01
        Minimum fraction of cells a gene must be expressed in to be kept for
        diffusion.  Genes that do not pass the filter are left unchanged.
    alpha : float in [0, 1], default 0.7
        Mixing factor between the smoothed matrix and the original raw counts.
        ``alpha=1`` → fully smoothed; ``alpha=0`` → no smoothing.
    **kwargs
        Ignored – kept for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, same shape as the input.
    """
    # ------------------------------------------------------------------ #
    # 1.  Load data – keep a float copy of the raw counts for later mixing
    # ------------------------------------------------------------------ #
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # dense float64
    if verbose:
        print("[magic_denoise] raw matrix shape :", X_raw.shape)

    n_cells, n_genes = X_raw.shape

    # ------------------------------------------------------------------ #
    # 2.  Gene filtering – remove extremely sparse genes
    # ------------------------------------------------------------------ #
    gene_mask = _select_genes(X_raw, min_cell_frac=min_gene_cells_frac)
    n_selected = int(gene_mask.sum())
    if verbose:
        print(f"[magic_denoise] selected {n_selected}/{n_genes} genes "
              f"(min cell fraction = {min_gene_cells_frac:.3f})")

    X_selected = X_raw[:, gene_mask]          # only the retained genes

    # ------------------------------------------------------------------ #
    # 3.  √‑transform + library‑size normalisation (each cell → sum ≈ 1)
    # ------------------------------------------------------------------ #
    X_sqrt = _sqrt_transform(X_selected)     # sqrt(counts)
    X_norm, sqrt_libsize = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )
    if verbose:
        per_cell_sum = X_norm.sum(axis=1)
        print("[magic_denoise] after sqrt + lib‑size norm – mean row sum:",
              per_cell_sum.mean())

    # ------------------------------------------------------------------ #
    # 4.  Build the affinity graph on the normalised, √‑transformed data
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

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
        print("[magic_denoise] graph built – cells:", graph.n_vertices,
              "features (selected genes):", graph.n_features)

    # ------------------------------------------------------------------ #
    # 5.  Choose representation for diffusion (approximate = PCA space)
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data = graph.data_nu            # low‑dimensional diffusion space
    elif solver == "exact":
        data = graph.data               # full‑dimensional space
    else:
        raise ValueError("solver must be 'approximate' or 'exact'")

    data_imputed = scprep.utils.toarray(data)   # dense for mat‑vec product

    # ------------------------------------------------------------------ #
    # 6.  Diffusion – apply the Markov operator `t` times
    # ------------------------------------------------------------------ #
    diff_op = graph.diff_op                     # (cells × cells) sparse matrix
    if t > 0:
        for step in range(t):
            data_imputed = diff_op.dot(data_imputed)
            if verbose:
                print(f"[magic_denoise] diffusion step {step + 1}/{t}")

    # ------------------------------------------------------------------ #
    # 7.  Bring the data back to the √‑normalised space (if needed)
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)
        if verbose:
            print("[magic_denoise] inverse_transform to √‑norm space done")

    # ------------------------------------------------------------------ #
    # 8.  Inverse √‑transform and per‑cell rescaling to original library size
    # ------------------------------------------------------------------ #
    # Square to undo the √‑transform
    imputed_sq = _inverse_sqrt_transform(data_imputed)   # shape (cells, kept genes)

    # Sum of squared values per cell (used for scaling)
    imputed_sq_sum = imputed_sq.sum(axis=1)               # shape (cells,)

    # Original (raw) library sizes – total UMI / read counts per cell
    raw_libsize = X_raw.sum(axis=1)                       # shape (cells,)

    # Protect against division by zero (should be extremely rare)
    imputed_sq_sum[imputed_sq_sum == 0] = 1e-12

    # Scale each cell so that its total count matches the original library size
    scale_factors = raw_libsize / imputed_sq_sum           # shape (cells,)
    imputed_counts_selected = imputed_sq * scale_factors[:, None]

    # ------------------------------------------------------------------ #
    # 9.  Re‑insert genes that were filtered out (they stay unchanged)
    # ------------------------------------------------------------------ #
    imputed_counts = np.zeros_like(X_raw, dtype=np.float64)
    imputed_counts[:, gene_mask] = imputed_counts_selected
    imputed_counts[:, ~gene_mask] = X_raw[:, ~gene_mask]

    # ------------------------------------------------------------------ #
    # 10.  Shrinkage – mix smoothed matrix with the original counts
    # ------------------------------------------------------------------ #
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    denoised = alpha * imputed_counts + (1.0 - alpha) * X_raw

    # Numerical noise may produce tiny negatives – clip them
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – denoised matrix stats:",
              denoised.min(), denoised.max(), denoised.mean(),
              "total sum:", denoised.sum())

    return denoised
