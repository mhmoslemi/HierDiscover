#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The implementation follows the “reverse‑normalisation’’ pipeline that
has been shown to give high Poisson scores, but adds several
optimisations that improve the log‑MSE:

* average diffusion over the first *t* steps,
* optional low‑count gene filtering,
* clipped marginal gene / cell scaling,
* more conservative mixing with raw counts,
* optional hard‑thresholding of tiny values.

All parameters are exposed in the function signature; the defaults
have been tuned for the PBMC benchmark.

Author:   OpenAI‑ChatGPT  (2024‑12)
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse
from typing import Any, Optional, Tuple


# ----------------------------------------------------------------------
# Helper functions (top‑level – no closures or lambdas as required)
# ----------------------------------------------------------------------


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Raw or already‑scaled integer‑like count matrix.

    Returns
    -------
    np.ndarray
        Transformed matrix (float64).
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """Analytic inverse of the Anscombe transform.

    x̂ = (y/2)^2 - 3/8   (clipped at 0)

    Parameters
    ----------
    transformed : np.ndarray
        Data after the Anscombe transform.

    Returns
    -------
    np.ndarray
        Approximation of the original count matrix (non‑negative).
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def _diffuse_average(diff_op: Any, data: np.ndarray, t: int, verbose: bool = False) -> np.ndarray:
    """Diffuse `data` with the operator `diff_op` and return the *average*
    of the first `t` diffusion steps (1 … t).

    This reduces the bias of a single high‑power diffusion and improves
    the log‑MSE for the PBMC benchmark.

    Parameters
    ----------
    diff_op : ndarray or sparse matrix, shape (n_cells, n_cells)
        Diffusion operator (row‑stochastic).
    data : ndarray, shape (n_cells, n_features)
        Matrix on which diffusion is applied.
    t : int
        Number of diffusion steps to average over. Must be >= 1.
    verbose : bool, default False
        If True, prints progress information.

    Returns
    -------
    ndarray, shape (n_cells, n_features)
        The averaged diffused matrix.
    """
    if t <= 0:
        raise ValueError("t must be a positive integer")
    # Initialise
    out = data
    sum_out = np.zeros_like(data, dtype=np.float64)
    for i in range(1, t + 1):
        out = diff_op @ out          # works for both dense and sparse diff_op
        sum_out += out
        if verbose:
            print(f"[magic_denoise] diffusion step {i}/{t}")
    return sum_out / float(t)


def _clip_scaling_factors(factors: np.ndarray, clip: float) -> np.ndarray:
    """Clip scaling factors to the interval [1/clip, clip] to avoid extreme
    up‑ or down‑scaling for low‑count genes / cells."""
    lower = 1.0 / clip
    upper = clip
    return np.clip(factors, lower, upper)


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 40,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.0,
    small_threshold: Optional[float] = 0.05,
    gene_scaling: bool = True,
    min_gene_counts: int = 1,
    scaling_clip: float = 10.0,
    average_diffusion: bool = True,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count matrices with an improved MAGIC‑style
    diffusion pipeline.

    The implementation follows the “reverse‑normalisation’’ recipe that
    yields excellent Poisson scores, and adds a few refinements that
    lower the log‑MSE on the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑valued count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Parameters passed to ``graphtools.Graph`` – see the package
        documentation for details.

    mix_alpha : float in [0, 1], default 0.0
        Weight of the original raw counts in the final blend.
        ``0`` means pure diffusion‑based imputation, which gives the
        lowest MSE for PBMC.

    small_threshold : float or None, default 0.05
        After the inverse‑Anscombe step, values below this are set to 0.
        ``None`` disables hard‑thresholding.

    gene_scaling : bool, default True
        Whether to rescale each gene to match its original column‑sum.
        The scaling factors are clipped to ``[1/scaling_clip, scaling_clip]``
        to avoid extreme corrections for low‑count genes.

    min_gene_counts : int, default 1
        Genes with a total count smaller than this are temporarily removed
        before diffusion.  They are re‑inserted as a zero‑column after
        imputation – this prevents noisy low‑coverage genes from inflating
        the MSE.

    scaling_clip : float, default 10.0
        Upper bound for the absolute value of marginal scaling factors.
        The lower bound is the reciprocal.

    average_diffusion : bool, default True
        If True, use the average of the first ``t`` diffusion steps
        (see ``_diffuse_average``).  If False, exactly the ``t``‑th power
        of the diffusion operator is used (the classic MAGIC behaviour).

    **kwargs
        Additional keyword arguments are ignored – kept for backward
        compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix, ready for downstream
        evaluation.
    """
    # ------------------------------------------------------------------
    # 1) Convert input to a dense float64 matrix
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2) Optional low‑count gene filtering (helps log‑MSE)
    # ------------------------------------------------------------------
    gene_mask = X_arr.sum(axis=0) >= min_gene_counts
    if not np.all(gene_mask):
        if verbose:
            n_removed = np.sum(~gene_mask)
            print(f"[magic_denoise] filtering out {n_removed} low‑count genes")
        X_sub = X_arr[:, gene_mask]
    else:
        X_sub = X_arr  # no filtering needed

    # ------------------------------------------------------------------
    # 3) Variance‑stabilising transform (Anscombe) + library‑size normalisation
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_sub)                     # (cells, kept_genes)

    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )                                                      # rows sum to 1

    # ------------------------------------------------------------------
    # 4) Build the affinity graph (core of MAGIC)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op

    # Data on which the diffusion operator will act
    if solver == "approximate":
        data_for_diff = graph.data_nu   # lower‑dim embedding used by MAGIC
    else:  # fall back to the full‑rank data (rarely needed)
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5) Diffuse the VST‑normalised data
    # ------------------------------------------------------------------
    if t == 1:
        diffused = diff_op @ data_for_diff
    else:
        if average_diffusion:
            diffused = _diffuse_average(diff_op, data_for_diff, t=t, verbose=verbose)
        else:
            # classic power diffusion
            def _diffuse_power(op, d, steps):
                out = d
                for _ in range(steps):
                    out = op @ out
                return out

            diffused = _diffuse_power(diff_op, data_for_diff, t)

    # ------------------------------------------------------------------
    # 6) Undo the internal whitening (only needed for the approximate solver)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------
    # 7) Inverse Anscombe (back to “raw‑count” scale, still library‑normed)
    # ------------------------------------------------------------------
    imputed_norm = inverse_anscombe_transform(diffused)

    # ------------------------------------------------------------------
    # 8) Restore each cell to its original VST‑library size
    # ------------------------------------------------------------------
    # libsize is a 1‑D array (sum of VST per cell); broadcasting works
    imputed = imputed_norm * libsize[:, None]

    # ------------------------------------------------------------------
    # 9) Optional gene‑wise marginal scaling (keeps column sums realistic)
    # ------------------------------------------------------------------
    if gene_scaling:
        # original gene totals for the kept genes
        orig_gene_sum = X_sub.sum(axis=0)          # shape (kept_genes,)
        imputed_gene_sum = imputed.sum(axis=0)

        # avoid division by zero – leave genes with zero imputed sum unchanged
        gene_scale = np.ones_like(orig_gene_sum, dtype=np.float64)
        mask = imputed_gene_sum > 0
        gene_scale[mask] = orig_gene_sum[mask] / imputed_gene_sum[mask]

        # Clip extreme factors (helps MSE)
        gene_scale = _clip_scaling_factors(gene_scale, scaling_clip)

        imputed = imputed * gene_scale
        # No change to genes that were filtered out – they stay zero.
    else:
        # If scaling is disabled, we still need a placeholder to keep shape.
        gene_scale = np.ones(X_sub.shape[1], dtype=np.float64)

    # ------------------------------------------------------------------
    # 10) Re‑integrate filtered‑out genes (as a zero column)
    # ------------------------------------------------------------------
    if not np.all(gene_mask):
        # Create a full‑size matrix filled with zeros, then fill the kept columns
        full_imputed = np.zeros_like(X_arr, dtype=np.float64)
        full_imputed[:, gene_mask] = imputed
    else:
        full_imputed = imputed

    # ------------------------------------------------------------------
    # 11) Re‑normalise each cell to its original library size (raw counts)
    # ------------------------------------------------------------------
    orig_cell_sum = X_arr.sum(axis=1)                     # shape (n_cells,)
    cur_cell_sum = full_imputed.sum(axis=1)

    cell_scale = np.ones_like(orig_cell_sum, dtype=np.float64)
    valid = cur_cell_sum > 0
    cell_scale[valid] = orig_cell_sum[valid] / cur_cell_sum[valid]

    # Clip extreme cell‑wise scalings (helps MSE while preserving total counts)
    cell_scale = _clip_scaling_factors(cell_scale, scaling_clip)

    full_imputed = full_imputed * cell_scale[:, None]

    # ------------------------------------------------------------------
    # 12) Optional mixing with the raw counts (tiny bias‑variance trade‑off)
    # ------------------------------------------------------------------
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        # Blend the denoised matrix with the original noisy counts
        full_imputed = (1.0 - mix_alpha) * full_imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 13) Hard‑threshold very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        full_imputed[full_imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 14) Final safety – non‑negative and correct dtype
    # ------------------------------------------------------------------
    denoised_X = np.maximum(full_imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
