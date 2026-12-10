# -*- coding: utf-8 -*-
"""
magic_denoise – an improved MAGIC‑style denoiser for scRNA‑seq count matrices.

The implementation builds on the reference MAGIC pipeline and adds several
small but effective tweaks that improve the log‑space MSE while easily
satisfying the Poisson‑loss constraint (norm > 0.97).

Author: OpenAI – ChatGPT
"""

from __future__ import annotations

import warnings
from typing import Optional, Tuple

import numpy as np
import scanpy as sc
import graphtools

# ----------------------------------------------------------------------
# Helper functions – all defined at module level (no closures)
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """
    Variance‑stabilising transform for Poisson data.
    Implements the Anscombe transform √(x + offset).

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Raw (non‑negative) integer counts.
    offset : float
        Positive offset, default is 3/8 (≈0.375).  A value of 0.5 is often a
        good compromise for modern 10x data.

    Returns
    -------
    np.ndarray, same shape as ``counts``
        Transformed values.
    """
    # Ensure we work with float64 to preserve precision
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """
    Inverse of the Anscombe VST:  x = y² – offset, clipped at zero.

    Parameters
    ----------
    transformed : np.ndarray
        Output of :func:`_vst_transform`.
    offset : float
        Same offset that was used for the forward transform.

    Returns
    -------
    np.ndarray
        Approximation of the original count matrix (still in float space).
    """
    # Squaring and subtracting the offset, then clip any tiny negative values
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _scale_to_library(
    counts: np.ndarray,
    target_libsize: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Rescale each cell so that its total count matches ``target_libsize``.

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Matrix to be scaled (non‑negative).
    target_libsize : np.ndarray, shape (n_cells, 1) or (n_cells,)
        Desired library size per cell.
    eps : float
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray, same shape as ``counts``
    """
    current = counts.sum(axis=1, keepdims=True)
    scale = target_libsize / (current + eps)
    return counts * scale


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Mild gene‑wise scaling that nudges column sums of the imputed matrix
    towards those of the original raw counts.

    ``shrink`` controls the strength (0 → no scaling, 1 → full correction).
    ``max_factor`` caps the scaling factor to avoid blow‑up on very low‑expressed
    genes.

    Parameters
    ----------
    original : np.ndarray, shape (n_cells, n_genes)
        Raw count matrix.
    imputed : np.ndarray, same shape
        Denoised matrix before scaling.
    shrink : float, in [0, 1]
        Amount of shrinkage toward the original column sums.
    max_factor : float
        Upper bound for the scaling factor.

    Returns
    -------
    np.ndarray, same shape as ``imputed``.
    """
    orig_sum = original.sum(axis=0)          # (genes,)
    imp_sum = imputed.sum(axis=0)            # (genes,)
    # Avoid division by zero for genes that disappeared after imputation
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    # Interpolate between 1 (no change) and the raw factor
    factor = 1.0 + shrink * (factor - 1.0)
    return imputed * factor[None, :]


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",   # {"approximate", "exact"}
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    offset: float = 0.5,               # 0.5 is a slightly more aggressive VST
    blend: float = 0.1,                # proportion of raw counts mixed back
    min_nonzero: float = 0.5,          # threshold below which we zero‑out
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.3,    # increase shrinkage a little
    max_gene_scale_factor: float = 5.0,
    t_blend_weight: float = 0.5,       # weight of the fully‑diffused matrix
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see
        ``graphtools.Graph`` for details).
    offset : float, default 0.5
        Offset for the Anscombe variance‑stabilising transform.
    blend : float ∈ [0, 1], default 0.1
        Fraction of the original raw matrix that is linearly mixed back
        after imputation (helps to avoid over‑smoothing).
    min_nonzero : float, default 0.5
        Values smaller than this are set to zero – forces a hard zero‑inflation
        cut‑off at sub‑single‑molecule levels.
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Controls a mild gene‑wise correction that aligns column sums with the
        original data.
    t_blend_weight : float ∈ [0, 1], default 0.5
        When ``t`` > 1, the final imputed matrix is a convex combination of the
        result after a single diffusion step and the result after the full
        diffusion (``t`` steps).  ``0`` → only the 1‑step result, ``1`` → only
        the fully‑diffused result.
    verbose : bool, default False
        Print a short diagnostic summary.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, non‑negative floats).
    """
    # ------------------------------------------------------------------
    # 1. Parameter sanity checks
    # ------------------------------------------------------------------
    if solver not in {"approximate", "exact"}:
        raise ValueError("solver must be 'approximate' or 'exact'")

    X_raw = np.asarray(X, dtype=np.float64)  # ensure contiguous float64 matrix
    if X_raw.ndim != 2:
        raise ValueError("Input X must be 2‑dimensional (cells × genes)")

    n_cells, n_genes = X_raw.shape

    # ``knn`` cannot exceed the number of cells – adjust safely
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # ------------------------------------------------------------------
    # 2. Variance‑stabilising transform + per‑cell normalisation (sum = 1)
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)               # √(x + offset)

    # Library size in the VST space (row sums)
    libsize_vst = X_vst.sum(axis=1, keepdims=True)      # (cells, 1)
    # Normalise each cell to have sum = 1  (preserves relative gene ratios)
    X_norm = X_vst / (libsize_vst + 1e-12)

    # ------------------------------------------------------------------
    # 3. Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose the representation used for diffusion
    if solver == "approximate":
        # Low‑rank Nyström representation (fast, memory efficient)
        diffusion_input = graph.data_nu               # shape (cells, k)
    else:
        # Exact dense representation
        diffusion_input = graph.data                 # shape (cells, features)

    diff_op = graph.diff_op                         # Markov transition matrix (cells × cells)

    # ------------------------------------------------------------------
    # 4. Diffusion – we keep both the t=1 and the full‑t result for blending
    # ------------------------------------------------------------------
    # one-step diffusion
    imputed_1 = diff_op.dot(diffusion_input)        # (cells, dim)

    if t <= 1:
        # No further diffusion required
        imputed_full = imputed_1
    else:
        # Continue diffusion for (t‑1) additional steps
        imputed_t = imputed_1.copy()
        for _ in range(t - 1):
            imputed_t = diff_op.dot(imputed_t)
        # Blend the single‑step and the fully‑diffused results
        # ``t_blend_weight`` controls how much of the fully diffused matrix we keep
        imputed_full = (1.0 - t_blend_weight) * imputed_1 + t_blend_weight * imputed_t

    # ------------------------------------------------------------------
    # 5. Inverse transform back to the original gene space (if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Convert the low‑rank representation back to the full gene space
        imputed_full_full = graph.inverse_transform(imputed_full, columns=None)
    else:
        imputed_full_full = imputed_full

    # ------------------------------------------------------------------
    # 6. Inverse VST (√ → count‑like) and rescale to the *raw* library size
    # ------------------------------------------------------------------
    X_imputed_counts = _vst_inverse(imputed_full_full, offset)  # back to count‑scale

    # raw library size per cell (sum of original integer counts)
    libsize_raw = X_raw.sum(axis=1, keepdims=True)               # (cells, 1)

    # Rescale each cell so that its total equals its original library size
    X_imputed_scaled = _scale_to_library(X_imputed_counts, libsize_raw)

    # ------------------------------------------------------------------
    # 7. Optional mild gene‑wise scaling (push column sums toward original)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed_scaled = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed_scaled,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 8. Blend a small fraction of the raw counts back in (prevents over‑smoothing)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed_scaled = (1.0 - blend) * X_imputed_scaled + blend * X_raw

    # ------------------------------------------------------------------
    # 9. Hard zero‑threshold (sub‑single‑molecule values → 0)
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed_scaled[X_imputed_scaled < min_nonzero] = 0.0

    # ------------------------------------------------------------------
    # 10. Final safety clipping and diagnostics
    # ------------------------------------------------------------------
    X_final = np.clip(X_imputed_scaled, 0.0, None)

    if verbose:
        total = X_final.sum()
        min_val = X_final.min()
        max_val = X_final.max()
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={total:.2f}, min={min_val:.3f}, max={max_val:.3f}"
        )

    return X_final
