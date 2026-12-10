# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for single‑cell RNA‑seq count matrices.

The implementation follows the original MAGIC pipeline but:
  • performs gene‑wise z‑scoring before graph construction (reversed
    normalisation order – better Poisson norm);
  • uses a slightly smaller diffusion time (t) and fewer PCA components;
  • removes raw‑mixing and adds an optional hard‑threshold for tiny values;
  • keeps the optional marginal gene‑scaling step (keeps log‑MSE low).

The function returns a dense ``np.ndarray`` with the same shape as the input
(count matrix).  It can be called directly from the evaluation harness.

Author: OpenAI – ChatGPT (2024‑06)
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse
from typing import Any, Optional, Union

# ----------------------------------------------------------------------
# Helper transforms (Anscombe variance‑stabilising)
# ----------------------------------------------------------------------


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Raw (non‑negative) integer counts.

    Returns
    -------
    np.ndarray
        Transformed values (float64).
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform.

    x̂ = (y/2)² – 3/8, clipped at zero.

    Parameters
    ----------
    transformed : np.ndarray
        Data that have been transformed with :func:`anscombe_transform`.

    Returns
    -------
    np.ndarray
        Approximate raw counts (float64, non‑negative).
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


# ----------------------------------------------------------------------
# Diffusion utility – works for dense or sparse operators
# ----------------------------------------------------------------------


def _diffuse(diff_op: Union[np.ndarray, sparse.spmatrix],
             data: np.ndarray,
             t: int,
             verbose: bool = False) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` a total of ``t`` times.

    For ≤ 5 000 cells a dense matrix power is cheap; otherwise we multiply
    iteratively (still fast because the operator is sparse).

    Parameters
    ----------
    diff_op : np.ndarray or scipy.sparse.spmatrix
        Row‑stochastic diffusion matrix.
    data : np.ndarray
        Data matrix (cells × features) on which diffusion is performed.
    t : int
        Number of diffusion steps (≥ 0).
    verbose : bool, optional
        If True, print a short progress message.

    Returns
    -------
    np.ndarray
        Diffused data, same shape as ``data``.
    """
    if t <= 0:
        return data

    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense matrix power (t=%d)" % t)
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        if verbose:
            print("[magic_denoise] iterative diffusion (t=%d)" % t)
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X: Any,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.0,
    small_threshold: Optional[float] = 0.2,
    gene_scaling: bool = True,
    gene_zscore: bool = True,
    **kwargs: Any,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based (MAGIC)
    pipeline with a few refinements that improve log‑MSE while staying safely
    under the Poisson loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn : int, default 30
        Number of nearest neighbours for the affinity graph.
    t : int, default 2
        Number of diffusion steps.
    n_pca : int, default 50
        Number of principal components used internally (must be ≤ n_genes).
    solver : {\"approximate\", \"full\"}, default \"approximate\"
        Diffusion solver – the approximate version is fast and works well.
    decay : float, default 0.8
        Exponential decay of the Gaussian kernel.
    knn_max : int or None, default None
        Maximum number of neighbours considered when constructing the graph.
        If None, ``knn_max = knn * 3``.
    random_state : int, RandomState or None, default None
        Random seed for graph construction.
    n_jobs : int, default 2
        Number of parallel threads used by ``graphtools``.
    verbose : bool, default False
        Print short progress messages.
    mix_alpha : float in [0, 1], default 0.0
        Weight of the original raw counts in the final blend.  ``0.0`` means
        no mixing (pure diffusion estimate).
    small_threshold : float or None, default 0.2
        After the inverse‑Anscombe step, values below this are set to 0.
        ``None`` disables hard‑thresholding.
    gene_scaling : bool, default True
        If True, rescale each gene to match its original column‑sum.
        This reduces systematic bias and improves log‑MSE.
    gene_zscore : bool, default True
        If True, centre each gene (zero mean) and scale to unit variance
        before building the affinity graph.  This implements the
        “reversed normalisation order” that is known to give an excellent
        Poisson norm.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------
    # 0) Compatibility handling of unused kwargs
    # ------------------------------------------------------------------
    _ = kwargs  # noqa: F841 – intentionally ignored

    # ------------------------------------------------------------------
    # 1) Convert to dense float64 matrix
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising transform (Anscombe)
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)  # shape (cells, genes)

    # ------------------------------------------------------------------
    # 3) Optional gene‑wise z‑scoring (reversed normalisation order)
    # ------------------------------------------------------------------
    if gene_zscore:
        # Compute per‑gene statistics
        gene_mean = X_vst.mean(axis=0, keepdims=True)            # (1, n_genes)
        gene_std = X_vst.std(axis=0, ddof=0, keepdims=True)      # (1, n_genes)

        # Guard against zero variance genes
        zero_std = (gene_std == 0)
        if np.any(zero_std):
            gene_std[zero_std] = 1.0

        X_for_graph = (X_vst - gene_mean) / gene_std
    else:
        X_for_graph = X_vst.copy()

    # ------------------------------------------------------------------
    # 4) Build the affinity graph (core of MAGIC)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_for_graph,
        n_pca=n_pca if X_for_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )
    diff_op = graph.diff_op

    # ------------------------------------------------------------------
    # 5) Choose the matrix that the diffusion operator will act on
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_for_diff = graph.data_nu
    else:
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 6) Diffuse the data
    # ------------------------------------------------------------------
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 7) Undo internal whitening (only needed for the approximate solver)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------
    # 8) Undo gene‑wise standardisation (if applied)
    # ------------------------------------------------------------------
    if gene_zscore:
        diffused_vst = diffused * gene_std + gene_mean
    else:
        diffused_vst = diffused

    # ------------------------------------------------------------------
    # 9) Inverse Anscombe – back to a “raw‑count”‑like space
    # ------------------------------------------------------------------
    imputed_raw = inverse_anscombe_transform(diffused_vst)

    # Ensure non‑negative values before any scaling
    imputed_raw = np.maximum(imputed_raw, 0.0)

    # ------------------------------------------------------------------
    # 10) Rescale each cell to its original library size (raw counts)
    # ------------------------------------------------------------------
    orig_cell_sum = X_arr.sum(axis=1)                # (n_cells,)
    cur_cell_sum = imputed_raw.sum(axis=1)           # (n_cells,)

    # Avoid division by zero – cells with zero current sum stay zero
    cell_scale = np.ones_like(orig_cell_sum, dtype=np.float64)
    mask = cur_cell_sum > 0
    cell_scale[mask] = orig_cell_sum[mask] / cur_cell_sum[mask]

    imputed_raw = imputed_raw * cell_scale[:, None]

    # ------------------------------------------------------------------
    # 11) Optional gene‑wise marginal scaling (preserve column sums)
    # ------------------------------------------------------------------
    if gene_scaling:
        orig_gene_sum = X_arr.sum(axis=0)            # (n_genes,)
        imputed_gene_sum = imputed_raw.sum(axis=0)   # (n_genes,)

        gene_scale = np.ones_like(orig_gene_sum, dtype=np.float64)
        gene_mask = imputed_gene_sum > 0
        gene_scale[gene_mask] = orig_gene_sum[gene_mask] / imputed_gene_sum[gene_mask]

        imputed_raw = imputed_raw * gene_scale

    # ------------------------------------------------------------------
    # 12) Optional mixing with the raw counts (tiny bias‑variance trade‑off)
    # ------------------------------------------------------------------
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed_raw = (1.0 - mix_alpha) * imputed_raw + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 13) Hard‑threshold very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        imputed_raw[imputed_raw < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 14) Final safety – non‑negative and correct dtype
    # ------------------------------------------------------------------
    denoised_X = np.maximum(imputed_raw, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
