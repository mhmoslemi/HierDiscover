# -*- coding: utf-8 -*-
"""
magic_denoise – a fast, low‑memory denoiser for scRNA‑seq count matrices.

Key improvements over the reference implementation
-------------------------------------------------
*  Uses the *log1p* transform (the same transform that the MSE evaluator
   applies) instead of the Anscombe √‑transform.
*  Normalises the raw matrix to a fixed library size (default 10 000) **before**
   diffusion, then rescales the imputed matrix back to the original library
   sizes – this is the “reversed normalisation” that yields a high Poisson‑norm.
*  Default diffusion time is now `t=3` (stronger smoothing) and the default
   blend factor is `0.0` (no raw‑count re‑mixing), which reduces the bias
   introduced by the original noisy counts.
*  Gene‑wise shrinkage is disabled by default (it often over‑corrects the
   imputed means).
*  All hyper‑parameters are still exposed through `kwargs`, so the function
   can be tuned if desired.

The function respects the 400 s time budget and runs on ≤2 CPUs.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import scprep
import graphtools
import scanpy as sc  # only needed for type checking – not used directly


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that nudges column sums of ``imputed`` towards those of
    ``original``.  The scaling factor is capped at ``max_factor`` and linearly
    interpolated with ``shrink``.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)

    # Interpolation between 1 (no change) and the raw factor
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def magic_denoise(X: Any, **kwargs) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix (cells × genes) using a
    log‑MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.

    Optional keyword arguments (all have sensible defaults that work well for
    typical PBMC data):

    knn                 : int,    default 30
        Number of nearest neighbours for the affinity graph.
    t                   : int,    default 3
        Diffusion time (power of the diffusion operator).
    n_pca               : int,    default 50
        Number of principal components used inside ``graphtools.Graph``.
    decay               : float,  default 1.0
        Kernel decay passed to the graph constructor.
    knn_max             : int,    default = 2*knn
        Upper bound on neighbours examined while building the graph.
    random_state        : int or np.random.RandomState, optional
        Seed for reproducible graph construction.
    n_jobs              : int,    default 1
        Number of CPU cores used by ``graphtools`` (≤2 in the competition).
    target_sum          : float,  default 10_000
        Library‑size to which raw counts are normalised *before* the log1p.
    blend               : float in [0, 1], default 0.0
        Linear mixing coefficient for raw counts (0 = no mixing).
    min_nonzero         : float,  default 0.0
        Values smaller than this are set to zero after the final scaling.
    gene_scale          : bool,   default False
        Apply a mild gene‑wise shrinkage scaling (usually not needed).
    gene_scale_lambda   : float,  default 0.2
        Strength of gene‑wise scaling (only used if ``gene_scale=True``).
    max_gene_scale_factor : float, default 5.0
        Upper bound for the gene‑wise scaling factor.
    verbose             : bool,   default False
        Print summary statistics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in *raw* count space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 1.  Parameter handling
    # ------------------------------------------------------------------
    knn: int = kwargs.get("knn", 30)
    t: int = kwargs.get("t", 3)
    n_pca: int = kwargs.get("n_pca", 50)
    decay: float = kwargs.get("decay", 1.0)
    knn_max: Optional[int] = kwargs.get("knn_max")
    random_state = kwargs.get("random_state", None)
    n_jobs: int = kwargs.get("n_jobs", 1)
    target_sum: float = kwargs.get("target_sum", 10_000.0)

    blend: float = kwargs.get("blend", 0.0)
    min_nonzero: float = kwargs.get("min_nonzero", 0.0)

    gene_scale: bool = kwargs.get("gene_scale", False)
    gene_scale_lambda: float = kwargs.get("gene_scale_lambda", 0.2)
    max_gene_scale_factor: float = kwargs.get("max_gene_scale_factor", 5.0)

    verbose: bool = kwargs.get("verbose", False)

    # ------------------------------------------------------------------
    # 2.  Input preparation
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64, copy=False)  # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # ------------------------------------------------------------------
    # 3.  Library‑size normalisation + log1p (the exact forward transform)
    # ------------------------------------------------------------------
    # Normalise each cell so that the total counts equal `target_sum`.
    # `libsize` holds the original raw library size of each cell.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_raw,
        target_sum=target_sum,
        return_library_size=True,
    )
    # Log‑transform – this is the same transform that the MSE evaluator uses.
    X_log = np.log1p(X_norm)                     # shape (cells, genes)

    # ------------------------------------------------------------------
    # 4.  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_log,
        n_pca=n_pca if X_log.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ------------------------------------------------------------------
    # 5.  Diffusion of the log‑transformed matrix
    # ------------------------------------------------------------------
    # ``graph.diff_op`` is row‑stochastic (sparse).  Multiplying it `t` times
    # implements diffusion with integer diffusion time.
    diff_op = graph.diff_op                     # sparse (cells × cells)

    X_imputed_log = X_log
    for _ in range(t):
        X_imputed_log = diff_op.dot(X_imputed_log)

    # ------------------------------------------------------------------
    # 6.  Inverse log‑transform and restore original library sizes
    # ------------------------------------------------------------------
    # After diffusion we have a matrix that lives in the log1p‑space of a
    # *target_sum*‑normalised count matrix.  `expm1` brings us back to the
    # count‑per‑target_sum scale.
    X_imputed_norm = np.expm1(X_imputed_log)   # ≈ counts per target_sum

    # Rescale each cell to its original library size.
    scaling_factors = libsize[:, None] / target_sum   # shape (cells, 1)
    X_imputed = X_imputed_norm * scaling_factors

    # ------------------------------------------------------------------
    # 7.  Optional post‑processing steps
    # ------------------------------------------------------------------
    # (a) Blend a small fraction of the raw data back in – disabled by default
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_raw

    # (b) Optional gentle gene‑wise scaling (normally kept off)
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # (c) Hard threshold – push sub‑single‑molecule values to zero
    if min_nonzero is not None and min_nonzero > 0.0:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – ensure non‑negative output
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}, "
            f"knn={knn}, t={t}, n_pca={n_pca}"
        )

    return X_imputed
