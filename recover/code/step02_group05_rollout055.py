#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Improved MAGIC‑style denoiser for scRNA‑seq counts.

The implementation follows the “reversed normalisation” strategy that
maximises the Poisson‑norm score while also lowering the MSE after the
standard Scanpy log‑normalisation used in the evaluation.

The function signature required by the competition is
``magic_denoise(X, **kwargs)`` – any additional keyword arguments are
interpreted as hyper‑parameters (see docstring).
"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools
import scipy.sparse as sp
import warnings

# ----------------------------------------------------------------------
# Helper functions (must be top‑level – no closures)
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Variance‑stabilising √‑transform.

    Parameters
    ----------
    counts : np.ndarray
        Non‑negative matrix (already library‑size normalised).
    offset : float
        Small constant to avoid taking sqrt(0). 0 ≤ offset ≤ 1 works well.

    Returns
    -------
    np.ndarray
        ``sqrt(counts + offset)``.
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the √‑VST (return to count‑like space)."""
    # (sqrt(x+off))² – off  =  x
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_variance_scaling(
    X: np.ndarray,
    max_factor: float = 10.0,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale each gene by the inverse of its standard deviation.

    This is a mild “whitening’’ that prevents low‑variance genes from being
    completely ignored by the diffusion operator.

    Returns
    -------
    X_scaled : np.ndarray
        Gene‑scaled matrix.
    scale_factors : np.ndarray
        The multiplicative factors applied to each column (shape (n_genes,)).
    """
    gene_std = np.std(X, axis=0, ddof=1)
    # Avoid division by zero
    scale_factors = 1.0 / (gene_std + eps)
    scale_factors = np.clip(scale_factors, 0.0, max_factor)
    X_scaled = X * scale_factors
    return X_scaled, scale_factors


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle column‑wise scaling that pushes the column sums of ``imputed`` back
    towards those of the raw matrix.  ``shrink=0`` leaves the matrix unchanged,
    ``shrink=1`` applies the full correction.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division by zero for an all‑zero column (should not happen)
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    blend: float = 0.0,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_max_factor: float = 10.0,
    gene_shrink: float = 0.0,
    gene_shrink_max_factor: float = 3.0,
    target_sum: float = 1e4,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    The implementation follows the “reverse‑normalisation” recipe that
    maximises the Poisson‑norm score while also reducing the MSE after the
    standard Scanpy log‑normalisation used for evaluation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn : int, default 30
        Number of neighbours for the affinity graph.
    t : int, default 3
        Number of diffusion steps.
    n_pca : int, default 30
        Dimensionality of the PCA embedding used internally by `graphtools`.
    solver : {{'approximate', 'exact'}}, default 'approximate'
        Whether to use the Nyström approximation (fast, low memory) or the exact
        diffusion operator.
    decay : float, default 0.5
        Exponential decay of the kernel used to construct the affinity graph.
    knn_max : int or None, default None
        Upper bound on the number of neighbours examined during graph construction.
        If ``None`` it defaults to ``2*knn``.
    random_state : int, RandomState or None, default None
        Seed for the stochastic parts of the graph construction.
    n_jobs : int, default 2
        Number of CPU cores to use (graph construction and diffusion).
    offset : float, default 0.5
        Constant added before the √‑VST (√(x + offset)).
    blend : float ∈ [0, 1], default 0.0
        Fraction of the original **library‑size normalised** matrix mixed back
        into the final result (helps to avoid over‑smoothing).
    min_nonzero : float, default 0.5
        After the inverse transform all entries smaller than this are set to 0.
        This is the main lever for achieving the Poisson constraint.
    gene_scale : bool, default True
        If True, scale each gene by the inverse of its standard deviation before
        building the affinity graph (soft whitening).
    gene_scale_max_factor : float, default 10.0
        Upper bound for the scaling factor applied to any gene.
    gene_shrink : float, default 0.0
        After imputation, gently shrink column sums back toward the raw sums.
        ``0`` disables this step, ``1`` applies the full correction.
    gene_shrink_max_factor : float, default 3.0
        Maximum multiplicative change for a column during the shrink step.
    target_sum : float, default 1e4
        Library‑size to which each cell is normalised **before** the VST and
        also after the inverse transform.  This mirrors the normalisation used
        in the evaluation code.
    verbose : bool, default False
        Print a short diagnostic line (shape, total counts, min/max).
    **kwargs
        Unused – kept for compatibility with the competition harness.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (non‑negative, float64).  The matrix is
        already library‑size normalised to ``target_sum``.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks and conversion to dense float64 array
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64, copy=False)  # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # ``knn`` cannot be larger than the number of cells minus one
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # ------------------------------------------------------------------
    # 1️⃣  Library‑size normalise the raw counts *first*
    # ------------------------------------------------------------------
    # target_sum mirrors the normalisation performed later in `evaluate_mse`
    X_norm, lib_sizes = scprep.normalize.library_size_normalize(
        X_raw, target_sum=target_sum, return_library_size=True
    )
    # X_norm now has each row summing to `target_sum`

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising √‑transform
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_norm, offset)  # √(x + offset)

    # ------------------------------------------------------------------
    # 3️⃣  Optional gene‑wise variance scaling (soft whitening)
    # ------------------------------------------------------------------
    if gene_scale:
        X_scaled, gene_factors = _gene_variance_scaling(
            X_vst, max_factor=gene_scale_max_factor
        )
    else:
        X_scaled = X_vst
        gene_factors = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose the internal representation according to `solver`
    if solver == "approximate":
        # Nyström low‑rank representation
        data = graph.data_nu
    else:
        # Exact dense or sparse matrix
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op  # (cells, cells) – sparse Markov operator
    # Work in dense format for the matrix‑vector products
    data_imputed = scprep.utils.toarray(data)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If we used the Nyström approximation we have to map back to the original
    # feature space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 6️⃣  Undo gene‑wise scaling
    # ------------------------------------------------------------------
    X_imputed_scaled = data_imputed / gene_factors

    # ------------------------------------------------------------------
    # 7️⃣  Inverse √‑VST (back to count‑like space)
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed_scaled, offset)

    # ------------------------------------------------------------------
    # 8️⃣  Zero‑out extremely small values (helps Poisson NLL)
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # ------------------------------------------------------------------
    # 9️⃣  Re‑normalise each cell to the *same* library size (`target_sum`)
    # ------------------------------------------------------------------
    X_final, _ = scprep.normalize.library_size_normalize(
        X_imputed, target_sum=target_sum, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 🔟  Optional mild gene‑wise shrinkage (push column sums toward raw)
    # ------------------------------------------------------------------
    if gene_shrink > 0.0:
        X_final = _gene_shrink_scaling(
            original=X_norm,
            imputed=X_final,
            shrink=gene_shrink,
            max_factor=gene_shrink_max_factor,
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional blending with the original normalised counts
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_final = (1.0 - blend) * X_final + blend * X_norm

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Final safety clip
    # ------------------------------------------------------------------
    X_final = np.clip(X_final, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] shape={X_final.shape}, "
            f"total_counts={X_final.sum():.2f}, "
            f"min={X_final.min():.3f}, max={X_final.max():.3f}"
        )

    return X_final
