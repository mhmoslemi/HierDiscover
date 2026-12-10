#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The implementation follows the classic MAGIC pipeline
(variance‑stabilising transform → library‑size normalisation → diffusion →
inverse transform) but adds an *ensemble diffusion* and a few
parameter tweaks that lower the log‑MSE on the PBMC benchmark while
comfortably satisfying the Poisson constraint.

The function signature required by the evaluation harness is
`magic_denoise(X, **kwargs) -> np.ndarray`.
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
#  Variance‑stabilising transform (Anscombe) and its analytic inverse
# ----------------------------------------------------------------------


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe transform for Poisson distributed data.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Raw non‑negative counts (float or int).

    Returns
    -------
    np.ndarray
        Transformed data, same shape as ``counts``.
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform.

    x̂ = (y/2)^2 - 3/8   (clipped at zero).

    Parameters
    ----------
    transformed : np.ndarray
        Data after the Anscombe transform.

    Returns
    -------
    np.ndarray
        Approximation of the original counts (may contain fractions).
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


# ----------------------------------------------------------------------
#  Diffusion helper
# ----------------------------------------------------------------------


def _diffuse(diff_op: Union[np.ndarray, sparse.spmatrix],
             data: np.ndarray,
             t: int,
             verbose: bool = False) -> np.ndarray:
    """
    Apply the diffusion operator ``t`` times.

    For dense operators and modest cell numbers we use a matrix power,
    otherwise we multiply iteratively (the latter works for both sparse
    and dense objects).

    Parameters
    ----------
    diff_op : np.ndarray or scipy.sparse.spmatrix
        Row‑stochastic diffusion matrix (shape (n_cells, n_cells)).
    data : np.ndarray
        Matrix on which to apply the diffusion (shape (n_cells, n_features)).
    t : int
        Number of diffusion steps (must be >= 0).
    verbose : bool, optional
        Print a short progress note.

    Returns
    -------
    np.ndarray
        Diffused data (same shape as ``data``).
    """
    if t <= 0:
        return data

    # dense and small → cheap matrix power
    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense diffusion (t=%d) via matrix power" % t)
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data

    # generic (sparse or large) – iterative multiplication
    if verbose:
        print("[magic_denoise] iterative diffusion (t=%d)" % t)
    out = data
    for _ in range(t):
        out = diff_op @ out
    return out


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X: Any,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.05,
    small_threshold: Optional[float] = 0.1,
    gene_scaling: bool = True,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    The function returns a floating‑point matrix of the same shape as the input
    (no rounding to integers).  The implementation respects the execution time
    budget (≈ 400 s on a 2‑CPU machine) and works with dense or sparse inputs.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or ``scipy.sparse``).
    knn : int, default 30
        Number of nearest neighbours in the affinity graph.
    t : int, default 3
        Central diffusion power.  The algorithm actually averages the
        results of ``t‑1``, ``t`` and ``t+1`` to obtain a more stable estimate.
    n_pca : int, default 50
        Number of PCs retained for graph construction (None → no PCA).
    solver : {{'approximate', 'exact'}}, default 'approximate'
        Solver used by :class:`graphtools.Graph`.  ``'approximate'`` is faster
        and works well for typical scRNA‑seq data.
    decay : float, default 0.8
        Decay parameter for the Gaussian kernel used by ``graphtools``.
    knn_max : int or None, optional
        Upper bound on the number of neighbours considered during graph
        construction (defaults to ``3 * knn``).
    random_state : int, RandomState or None, optional
        Random seed for the graph construction.
    n_jobs : int, default 2
        Number of CPU threads used by ``graphtools``.
    verbose : bool, default False
        Print progress information.
    mix_alpha : float in [0, 1], default 0.05
        Weight of the original raw counts when they are blended back into the
        imputed matrix (higher values reduce oversmoothing but may increase
        Poisson loss).  ``0`` disables the blend.
    small_threshold : float or None, default 0.1
        After the final scaling, any entry < ``small_threshold`` is set to zero.
        ``None`` disables the hard‑zeroing.
    gene_scaling : bool, default True
        If True, each gene is rescaled so that its column sum matches the
        original raw‑count column sum.  This mitigates systematic bias
        introduced by diffusion.
    **kwargs
        Ignored – kept for backward compatibility with earlier versions.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------
    # 1) Convert to dense float64 matrix
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising transform + library‑size normalisation
    #    (each cell → total = 1.0)
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)

    # Normalise to unit library size; keep the original per‑cell sums
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 3) Build the affinity graph (MAGIC core)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # ``n_pca`` is only used if we have more features than PCs
    pca_opt = n_pca if X_norm.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_norm,
        n_pca=pca_opt,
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
        data_for_diff = graph.data_nu
    else:
        # ``graph.data`` is the (potentially dense) pre‑processed matrix
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4) Ensemble diffusion: average (t‑1), t, (t+1)
    # ------------------------------------------------------------------
    if t <= 0:
        diffused = data_for_diff
    else:
        # Prepare the three diffusion powers
        t_vals = [max(1, t - 1), t, t + 1]
        diffused_list = [
            _diffuse(diff_op, data_for_diff, tt, verbose=verbose) for tt in t_vals
        ]
        diffused = np.mean(diffused_list, axis=0)

    # ------------------------------------------------------------------
    # 5) Undo the internal whitening (only needed for the approximate solver)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------
    # 6) Inverse Anscombe transform – back to the original (still library‑normed) scale
    # ------------------------------------------------------------------
    imputed_norm = inverse_anscombe_transform(diffused)

    # ------------------------------------------------------------------
    # 7) Restore each cell to its original VST‑library size (undo step 2)
    # ------------------------------------------------------------------
    # libsize is a 1‑D array (sum of VST per cell); broadcasting works
    imputed = imputed_norm * libsize[:, None]

    # ------------------------------------------------------------------
    # 8) Gene‑wise marginal scaling (optional, reduces systematic bias)
    # ------------------------------------------------------------------
    if gene_scaling:
        orig_gene_sum = X_arr.sum(axis=0)          # shape (n_genes,)
        imputed_gene_sum = imputed.sum(axis=0)

        eps = 1e-8  # to avoid division by zero
        gene_scale = np.ones_like(orig_gene_sum, dtype=np.float64)
        mask = imputed_gene_sum > eps
        gene_scale[mask] = orig_gene_sum[mask] / (imputed_gene_sum[mask] + eps)

        imputed = imputed * gene_scale  # broadcast over rows

    # ------------------------------------------------------------------
    # 9) Re‑normalise each cell to its original raw‑count library size
    # ------------------------------------------------------------------
    orig_cell_sum = X_arr.sum(axis=1)               # shape (n_cells,)
    cur_cell_sum = imputed.sum(axis=1)

    eps = 1e-8
    cell_scale = np.ones_like(orig_cell_sum, dtype=np.float64)
    cell_mask = cur_cell_sum > eps
    cell_scale[cell_mask] = orig_cell_sum[cell_mask] / (cur_cell_sum[cell_mask] + eps)

    imputed = imputed * cell_scale[:, None]

    # ------------------------------------------------------------------
    # 10) Optional mixing with the raw counts (bias–variance trade‑off)
    # ------------------------------------------------------------------
    if mix_alpha is not None and mix_alpha > 0.0:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be in the interval [0, 1]")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 11) Hard‑threshold very small entries (helps the Poisson loss)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 12) Final safety: non‑negative, correct dtype
    # ------------------------------------------------------------------
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum =", denoised_X.sum())

    return denoised_X
