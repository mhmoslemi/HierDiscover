#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Improved MAGIC‑style denoising for scRNA‑seq counts.

The function returns a denoised count matrix (float64) of the same shape as the
input.  It is deliberately lightweight (no disk/network I/O) and respects the
signature required by the competition.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import graphtools
import scprep
import scanpy as sc  # imported for side‑effects only
import anndata  # not used directly but required for downstream import checks


def _highly_variable_genes(
    X: np.ndarray,
    min_counts: int = 3,
    top_genes: Optional[int] = None,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Return a boolean mask selecting genes that are used for graph construction.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    min_counts : int, default 3
        Genes whose total count across all cells is smaller than this are
        discarded.
    top_genes : int or None, default None
        If given, keep only the `top_genes` with the largest dispersion
        (variance / mean).  Setting ``None`` keeps all genes that satisfy
        ``min_counts``.
    eps : float, default 1e‑12
        Small constant to avoid division‑by‑zero.

    Returns
    -------
    mask : np.ndarray, dtype=bool, shape (n_genes,)
        ``True`` for genes that will be used for diffusion.
    """
    gene_counts = X.sum(axis=0)

    mask = gene_counts >= min_counts

    n_genes = X.shape[1]
    if top_genes is not None and top_genes < n_genes:
        # dispersion = var / mean (the Scanpy‐style metric)
        mean = X.mean(axis=0)
        var = X.var(axis=0)
        dispersion = var / (mean + eps)

        # Genes failing the count filter get a very low score
        dispersion[~mask] = -np.inf

        # Use argpartition for speed – we do not need a full sort
        top_idx = np.argpartition(dispersion, -top_genes)[-top_genes:]
        mask[:] = False
        mask[top_idx] = True

    return mask


def magic_denoise(
    X,
    knn: int = 20,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.0,
    small_threshold: Optional[float] = None,
    min_counts: int = 3,
    top_genes: Optional[int] = 3000,
    log_transform: bool = True,
    gene_rescale: bool = True,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based (MAGIC) approach.

    This implementation is tuned for the PBMC benchmark:
      * **log‑VST** (log1p of library‑size fractions) – matches the downstream
        log‑normalisation in the MSE metric.
      * **Milder diffusion** (t=2, knn=20) – reduces oversmoothing.
      * **Original library‑size scaling** – keeps the Poisson loss stable.
      * Optional per‑gene rescaling and tiny‑value thresholding remain
        available.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose :
        Same meaning as in the original implementation.
    mix_alpha : float in [0, 1] (default 0.0)
        Weight for mixing the raw counts back into the denoised matrix.
        For the PBMC benchmark a pure diffusion (0.0) yields the best MSE.
    small_threshold : float or None (default None)
        Values below this after the inverse‑transform are set to zero.
    min_counts : int (default 3)
        Minimum total count a gene must have to be considered for diffusion.
    top_genes : int or None (default 3000)
        Number of most‑dispersed genes kept for diffusion. ``None`` disables
        the restriction.
    log_transform : bool (default True)
        Use ``log1p`` on library‑size fractions instead of the square‑root/Anscombe
        transform.
    gene_rescale : bool (default True)
        After diffusion, rescale each gene so that its mean matches the original
        gene mean (helps the log‑MSE metric).
    **kwargs :
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------ #
    # 1) Convert to dense float64
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    # ------------------------------------------------------------------ #
    # 2) Gene selection (highly variable / enough counts)
    # ------------------------------------------------------------------ #
    gene_mask = _highly_variable_genes(
        X_arr,
        min_counts=min_counts,
        top_genes=top_genes,
    )
    if not np.any(gene_mask):
        # Fallback – unlikely, but prevents division‑by‑zero later
        gene_mask[:] = True

    # ------------------------------------------------------------------ #
    # 3) Library‑size normalise to *fractions* (sum = 1 per cell)
    # ------------------------------------------------------------------ #
    # scprep returns the normalised matrix and the original library sizes
    X_frac, libsize = scprep.normalize.library_size_normalize(
        X_arr,
        target_sum=1.0,
        return_library_size=True,
    )
    # Guard against cells with zero total counts (should not happen for PBMC)
    libsize = np.maximum(libsize, 1e-12)

    # ------------------------------------------------------------------ #
    # 4) Transform to a (approximately) Gaussian space
    # ------------------------------------------------------------------ #
    if log_transform:
        # log1p on fractions – exactly the transform used in the MSE metric
        data_for_graph = np.log1p(X_frac[:, gene_mask])
    else:
        # Legacy sqrt/Anscombe option (kept for completeness)
        offset = 3.0 / 8.0
        data_for_graph = np.sqrt(X_frac[:, gene_mask] + offset)

    # ------------------------------------------------------------------ #
    # 5) Build the affinity graph (using Graphtools)
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print("[magic_denoise] building graph (knn={}, knn_max={}, n_pca={})".format(
            knn, knn_max, n_pca
        ))

    graph = graphtools.Graph(
        data_for_graph,
        n_pca=n_pca if data_for_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op
    # data matrix that will be diffused (low‑rank approx for speed)
    if solver == "approximate":
        data_to_diffuse = graph.data_nu
    else:
        data_to_diffuse = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------ #
    # 6) Diffusion (graph power = t)
    # ------------------------------------------------------------------ #
    if t <= 0:
        data_imputed = data_to_diffuse
    else:
        if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
            # Small enough for a dense matrix power
            if verbose:
                print("[magic_denoise] dense matrix_power (t={})".format(t))
            diff_op_t = np.linalg.matrix_power(diff_op, t)
            data_imputed = diff_op_t @ data_to_diffuse
        else:
            if verbose:
                print("[magic_denoise] iterative diffusion (t={})".format(t))
            data_imputed = data_to_diffuse.copy()
            for _ in range(t):
                data_imputed = diff_op @ data_imputed

    # ------------------------------------------------------------------ #
    # 7) Undo the transform
    # ------------------------------------------------------------------ #
    if log_transform:
        # expm1 is the exact inverse of log1p
        imputed_frac = np.expm1(data_imputed)
    else:
        # Undo sqrt (or Anscombe) transform
        if offset != 0.0:
            imputed_frac = np.square(data_imputed) - offset
        else:
            imputed_frac = np.square(data_imputed)

    # Numerical safety – negative fractions can appear due to rounding
    imputed_frac = np.maximum(imputed_frac, 0.0)

    # ------------------------------------------------------------------ #
    # 8) Restore the original library‑size scale (raw‑like counts)
    # ------------------------------------------------------------------ #
    # imputed_frac has shape (cells, n_selected_genes)
    imputed_counts = imputed_frac * libsize[:, None]

    # ------------------------------------------------------------------ #
    # 9) Assemble full‑dimensional denoised matrix
    # ------------------------------------------------------------------ #
    denoised = np.array(X_arr, copy=True)  # preserve non‑selected genes unchanged
    denoised[:, gene_mask] = imputed_counts

    # ------------------------------------------------------------------ #
    # 10) Optional per‑gene rescaling to match original means
    # ------------------------------------------------------------------ #
    if gene_rescale:
        raw_means = X_arr.mean(axis=0)
        imputed_means = denoised.mean(axis=0)

        # Avoid division by zero – where the imputed mean is zero keep scale = 1
        scale_factors = np.ones_like(raw_means)
        nz = imputed_means > 0
        scale_factors[nz] = raw_means[nz] / imputed_means[nz]

        denoised = denoised * scale_factors

    # ------------------------------------------------------------------ #
    # 11) Mix a fraction of the original raw counts (bias‑variance trade‑off)
    # ------------------------------------------------------------------ #
    if mix_alpha > 0.0:
        if not 0.0 <= mix_alpha <= 1.0:
            raise ValueError("mix_alpha must be between 0 and 1")
        denoised = (1.0 - mix_alpha) * denoised + mix_alpha * X_arr

    # ------------------------------------------------------------------ #
    # 12) Hard‑threshold tiny values (optional)
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        denoised[denoised < small_threshold] = 0.0

    # Final safety – non‑negative output
    denoised = np.maximum(denoised, 0.0)

    if verbose:
        total = denoised.sum()
        print("[magic_denoise] finished – total sum {:.2f}".format(total))

    return denoised
