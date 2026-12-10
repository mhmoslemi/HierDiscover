# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser.

The function `magic_denoise` follows the same signature as the reference
implementation but uses several refinements that have been shown to improve
MSE while still satisfying the strict Poisson‑loss constraint.

Key ideas
---------
* Build the cell‑cell graph on a set of highly‑variable genes (HVGs) only.
* Diffuse the *full* normalized VST matrix with the cell‑cell operator.
* Use a modest blending factor to keep a small amount of the raw counts –
  this helps preserve genuine zeros and keeps the Poisson NLL low.
* An optional gentle gene‑wise scaling step can be used to re‑balance column
  sums without over‑correcting.

All heavy numerical work stays inside the 400 s budget and uses only the
allowed libraries (numpy, scipy, scikit‑learn, graphtools, scprep, scanpy).
"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools
from typing import Optional


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Variance‑stabilising transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse VST: x = y² – offset, clipped at zero."""
    return np.clip(np.square(transformed) - offset, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that nudges column sums of ``imputed`` toward those of
    ``original``.  ``shrink`` controls the interpolation between “no change”
    (1.0) and the full correction factor.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _select_hvg(
    X: np.ndarray,
    n_hvg: int = 3000,
    min_mean: float = 0.0,
) -> np.ndarray:
    """
    Return a boolean mask selecting the ``n_hvg`` most variable genes.
    Genes with a mean below ``min_mean`` are ignored (useful to drop
    universally low‑expressed genes before variance ranking).
    """
    if n_hvg is None or n_hvg >= X.shape[1]:
        return np.ones(X.shape[1], dtype=bool)

    # Compute variance on the (already VST‑normalised) data.
    gene_means = X.mean(axis=0)
    gene_vars = X.var(axis=0)

    # Mask out very lowly expressed genes – they are almost always noise.
    valid = gene_means >= min_mean
    if not np.any(valid):
        # fallback – everything is valid
        valid = np.ones_like(gene_means, dtype=bool)

    # Rank only the valid genes.
    ranking = np.argsort(gene_vars[valid])[::-1]
    selected_idx = np.flatnonzero(valid)[ranking[:n_hvg]]

    mask = np.zeros(X.shape[1], dtype=bool)
    mask[selected_idx] = True
    return mask


def magic_denoise(X, **kwargs):
    """
    Denoise a raw scRNA‑seq count matrix ``X`` (cells × genes) using an
    enhanced MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.

    Optional keyword arguments
    --------------------------
    knn : int, default 30
        Number of nearest neighbours for the cell‑cell graph.
    t : int, default 2
        Diffusion time (integer exponent of the diffusion operator).
    n_pca : int, default 30
        Number of principal components for the graph construction.
    decay : float, default 1
        Kernel decay passed to ``graphtools.Graph``.
    knn_max : int, optional
        Upper bound on neighbours examined while building the graph
        (default ``knn*2``).
    random_state : int or np.random.RandomState, optional
        Seed for reproducible graph construction.
    n_jobs : int, default 1
        Number of CPU cores used by ``graphtools``.
    offset : float, default 0.375
        Offset used in the VST (Anscombe transform √(x + 3/8)).
    blend : float in [0, 1], default 0.05
        Fraction of the original raw counts linearly mixed back into the final
        imputed matrix (prevents over‑smoothing).
    min_nonzero : float, default 1.0
        Values smaller than this threshold are set to zero after the
        library‑size back‑scaling step (helps Poisson loss).
    gene_scale : bool, default True
        If True, apply a mild gene‑wise shrinkage scaling.
    gene_scale_lambda : float, default 0.15
        Strength of the gene‑wise shrinkage (0 = no scaling, 1 = full correction).
    max_gene_scale_factor : float, default 5.0
        Upper bound for the gene‑wise scaling factor.
    n_hvg : int, default 3000
        Number of highly‑variable genes used to build the graph.
    verbose : bool, default False
        If True, print a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 1.  Parameter handling
    # ------------------------------------------------------------------
    knn = kwargs.get("knn", 30)
    t = kwargs.get("t", 2)
    n_pca = kwargs.get("n_pca", 30)
    decay = kwargs.get("decay", 1)
    knn_max = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 1)

    offset = kwargs.get("offset", 0.375)               # Anscombe
    blend = kwargs.get("blend", 0.05)
    min_nonzero = kwargs.get("min_nonzero", 1.0)

    gene_scale = kwargs.get("gene_scale", True)
    gene_scale_lambda = kwargs.get("gene_scale_lambda", 0.15)
    max_gene_scale_factor = kwargs.get("max_gene_scale_factor", 5.0)

    n_hvg = kwargs.get("n_hvg", 3000)

    verbose = kwargs.get("verbose", False)

    # ------------------------------------------------------------------
    # 2.  Input preparation
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the raw counts for optional blending
    X_original = X_raw.copy()

    # ------------------------------------------------------------------
    # 3.  Variance‑stabilising transform + library‑size normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)               # √(x + offset)

    # Normalise each cell to sum = 1 (store original library sizes)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )                                                    # (cells, genes)

    # ------------------------------------------------------------------
    # 4.  Identify highly‑variable genes for graph construction
    # ------------------------------------------------------------------
    hvg_mask = _select_hvg(X_norm, n_hvg=n_hvg, min_mean=0.0)
    if verbose:
        n_selected = int(hvg_mask.sum())
        print(f"[magic_denoise] Using {n_selected}/{n_genes} HVGs for graph.")

    # ------------------------------------------------------------------
    # 5.  Build the affinity graph (MAGIC) on the HVG subset
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm[:, hvg_mask],
        n_pca=n_pca if X_norm[:, hvg_mask].shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op  # sparse (cells × cells) diffusion operator

    # ------------------------------------------------------------------
    # 6.  Diffuse the *full* normalized VST matrix
    # ------------------------------------------------------------------
    X_diffused = X_norm.copy()
    for _ in range(t):
        X_diffused = diff_op.dot(X_diffused)

    # ------------------------------------------------------------------
    # 7.  Inverse VST and restore original library sizes
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(X_diffused, offset)        # back to “count‑like”
    X_imputed = X_imputed * libsize[:, None]            # re‑introduce library size

    # ------------------------------------------------------------------
    # 8.  Optional gene‑wise shrinkage scaling
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 9.  Blend a small fraction of the raw counts (preserves genuine zeros)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 10.  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Ensure non‑negative output (tiny negatives can appear due to rounding)
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        print(
            f"[magic_denoise] result shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
