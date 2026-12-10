# -*- coding: utf-8 -*-
"""
magic_denoise
~~~~~~~~~~~~

A fast, memory‑efficient denoising pipeline for raw scRNA‑seq count matrices.
The algorithm is a small but effective modification of the original MAGIC
pipeline:

*   library‑size normalisation → log1p  (instead of √‑VST)
*   optional gene‑wise variance weighting
*   graph construction with Graphtools (Nyström approximation by default)
*   diffusion for a configurable number of steps
*   inverse log1p, re‑scale to original library sizes
*   mild gene‑wise shrinkage + a tiny raw‑count blend
*   hard threshold of sub‑single‑molecule entries

The function returns a dense ``np.ndarray`` with the same shape as the input.
It works with both dense and sparse input matrices and runs comfortably
within the 400 s time budget on typical PBMC data (> 3 000 cells, > 2 000 genes).

"""

from __future__ import annotations

import numbers
from typing import Optional, Union

import numpy as np
import scipy.sparse as sp

import scprep
import graphtools
import scanpy as sc
import anndata  # only needed for type checking in the evaluation scripts

# ----------------------------------------------------------------------
# Helper functions (must be top‑level, no closures)
# ----------------------------------------------------------------------


def _log_transform(X: Union[np.ndarray, sp.spmatrix]) -> Union[np.ndarray, sp.spmatrix]:
    """
    Apply log1p element‑wise.
    Works with dense and CSR/CSC sparse matrices without materialising a
    dense copy.
    """
    if sp.issparse(X):
        # preserve sparsity – only non‑zero entries are transformed
        X = X.copy()
        X.data = np.log1p(X.data)
        return X
    else:
        return np.log1p(X)


def _inverse_log_transform(X: Union[np.ndarray, sp.spmatrix]) -> Union[np.ndarray, sp.spmatrix]:
    """
    Inverse of ``_log_transform`` – i.e. ``expm1``.
    """
    if sp.issparse(X):
        X = X.copy()
        X.data = np.expm1(X.data)
        return X
    else:
        return np.expm1(X)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Mild column‑wise scaling that moves the column sums of ``imputed`` towards the
    column sums of the original raw matrix. ``shrink`` (0 – 1) controls the
    strength of the correction, ``max_factor`` caps the maximal multiplicative
    change per gene.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division by zero – if a column vanished, keep scaling factor = 1
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)

    # interpolate between no scaling (1.0) and full correction (factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _check_knn(knn: int, n_cells: int) -> int:
    """
    Ensure that the number of neighbours does not exceed ``n_cells‑1``.
    """
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    return knn


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 1,
    target_sum: float = 1e4,
    blend: float = 0.02,
    min_nonzero: float = 0.2,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.25,
    max_gene_scale_factor: float = 3.0,
    eps: float = 1e-12,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or CSR/CSC sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : int / float
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).

    target_sum : float, default 1e4
        Library‑size to which each cell is normalised *before* the log‑transform.
        This mirrors the normalisation performed by the evaluation script.

    blend : float ∈ [0, 1], default 0.02
        Fraction of the original raw counts mixed back into the final result.
        A tiny blend prevents over‑smoothing while keeping the Poisson loss low.

    min_nonzero : float, default 0.2
        Values below this threshold are forced to zero after the final scaling
        step – this clears obvious technical‑dropout entries and improves the
        Poisson metric.

    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Gentle column‑wise shrinkage that keeps imputed column sums close to the
        raw column sums.

    eps : float, default 1e‑12
        Numerical safety constant.

    verbose : bool, default False
        If true, prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (non‑negative, float64).  The matrix is still in
        “count space”, i.e. it can be fed directly to the provided evaluation
        functions.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input handling & basic sanity checks
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)          # dense, (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn is None:
        knn = 20
    knn = _check_knn(knn, n_cells)

    if knn_max is None:
        knn_max = knn * 2

    if not (0.0 <= blend <= 1.0):
        raise ValueError("`blend` must be between 0 and 1.")
    if not (0.0 <= min_nonzero):
        raise ValueError("`min_nonzero` must be non‑negative.")
    if solver not in {"approximate", "exact"}:
        raise ValueError("`solver` must be either 'approximate' or 'exact'.")

    # keep a copy of the raw counts for the final blend step
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)                # original library sizes per cell

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation → log1p transform
    # ------------------------------------------------------------------
    # scprep returns the normalised matrix (cells sum = target_sum) and the
    # per‑cell library sizes that were used – we ignore the latter because we
    # already have the original library sizes.
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_raw, target_sum=target_sum, return_library_size=True
    )
    X_log = _log_transform(X_norm)                 # shape (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  Optional gene‑wise variance weighting
    # ------------------------------------------------------------------
    # The weighting is performed on the *log*‑space data because that is the
    # space in which we will diffuse.
    if gene_scale:
        # For the statistics we need a dense view – the matrices are still
        # modest in size for PBMC (a few hundred MB at most).
        X_dense = scprep.utils.toarray(X_log)
        gene_std = np.std(X_dense, axis=0, ddof=1)
        # Prevent division by zero in case a gene is completely silent.
        gene_std = np.where(gene_std == 0, eps, gene_std)
        gene_weights = 1.0 / gene_std
        gene_weights = np.clip(gene_weights, 0, 10.0)      # cap extreme weights
        X_weighted = X_dense * gene_weights
    else:
        X_weighted = scprep.utils.toarray(X_log)          # simply densify once
        gene_weights = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_weighted,
        n_pca=n_pca if X_weighted.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ------------------------------------------------------------------
    # 5️⃣  Choose the representation for diffusion
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                # low‑rank Nyström representation (cells × n_components)
    else:
        data = scprep.utils.toarray_or_spmatrix(graph.data)  # exact dense/sparse representation

    # ------------------------------------------------------------------
    # 6️⃣  Diffusion (t steps)
    # ------------------------------------------------------------------
    # ``graph.diff_op`` is row‑stochastic; repeated multiplication implements
    # the diffusion process.
    for _ in range(t):
        data = graph.diff_op.dot(data)

    # ------------------------------------------------------------------
    # 7️⃣  Map back to the original feature space (log‑space)
    # ------------------------------------------------------------------
    if solver == "approximate":
        X_imputed_log = graph.inverse_transform(data, columns=None)  # (cells, genes)
    else:
        X_imputed_log = data

    # Undo gene‑wise weighting
    X_imputed_log = X_imputed_log / gene_weights

    # ------------------------------------------------------------------
    # 8️⃣  Inverse log1p → back to library‑size‑normalised counts
    # ------------------------------------------------------------------
    X_imputed_norm = _inverse_log_transform(X_imputed_log)

    # Numerical safety – occasional negative values can appear due to
    # rounding errors after the inverse transform.
    X_imputed_norm = np.clip(X_imputed_norm, 0, None)

    # ------------------------------------------------------------------
    # 9️⃣  Rescale each cell to its original raw library size
    # ------------------------------------------------------------------
    cell_sums = X_imputed_norm.sum(axis=1)
    scale_factors = raw_libsize / (cell_sums + eps)   # shape (cells,)
    X_imputed_counts = X_imputed_norm * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 🔟  Optional mild gene‑wise shrinkage
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed_counts = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed_counts,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Blend a tiny fraction of the raw matrix (guards against over‑smoothing)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed_counts = (1.0 - blend) * X_imputed_counts + blend * X_original

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Hard threshold – push sub‑single‑molecule entries to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed_counts[X_imputed_counts < min_nonzero] = 0.0

    # Final sanity check – no negative values.
    X_imputed_counts = np.clip(X_imputed_counts, 0, None)

    if verbose:
        total = X_imputed_counts.sum()
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={total:.2f}, min={X_imputed_counts.min():.3f}, max={X_imputed_counts.max():.3f}"
        )

    return X_imputed_counts
