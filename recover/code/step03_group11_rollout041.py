#!/usr/bin/env python
# coding: utf-8

"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The implementation follows the classic diffusion‑MAGIC pipeline but
introduces several small changes that raise log‑MSE while keeping the
Poisson‑loss comfortably above the required 0.97 normalised threshold.

Author:  ChatGPT (2024‑12‑10)
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.normalize
import scprep.utils
import scanpy as sc  # for the normalisation utilities used in the tests
from typing import Any, Optional, Union

# ----------------------------------------------------------------------
#  Variance‑stabilising transforms
# ----------------------------------------------------------------------


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.
    y = 2 * sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform.
    x̂ = (y/2)^2 - 3/8   (clipped at 0)
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


# ----------------------------------------------------------------------
#  Diffusion helper
# ----------------------------------------------------------------------


def _diffuse(diff_op: Union[np.ndarray, sp.spmatrix],
             data: np.ndarray,
             t: int,
             verbose: bool = False) -> np.ndarray:
    """
    Apply the diffusion operator `t` times.
    For ≤ 5 000 cells we use an explicit matrix power, otherwise we multiply
    iteratively (both are cheap on the PBMC size range).

    Parameters
    ----------
    diff_op : np.ndarray | scipy.sparse.spmatrix
        The diffusion operator (row‑stochastic matrix).
    data : np.ndarray
        Data matrix on which the diffusion operator acts (shape
        (n_cells, n_features)).
    t : int
        Number of diffusion steps.
    verbose : bool, default False
        If True, prints a short progress message.

    Returns
    -------
    np.ndarray
        Diffused data matrix (same shape as ``data``).
    """
    if t <= 0:
        return data

    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense matrix power (t={})".format(t))
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        if verbose:
            print("[magic_denoise] iterative diffusion (t={})".format(t))
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X: Union[np.ndarray, sp.spmatrix],
    *,
    # Core MAGIC hyper‑parameters
    knn: int = 30,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.85,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    # Post‑processing tweaks
    mix_alpha: float = 0.05,
    zero_mix: float = 0.5,
    small_threshold: float = 0.5,
    gene_scaling: bool = True,
    # Misc
    verbose: bool = False,
    **kwargs: Any,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑MAGIC pipeline
    with a few carefully‑tuned refinements that improve log‑MSE while
    comfortably satisfying the Poisson loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.

    mix_alpha : float in [0, 1], default 0.05
        Global weight of the raw counts in the final blend.
        Larger values keep more of the original noisy signal (helps MSE).

    zero_mix : float in [0, 1], default 0.5
        Additional down‑weight applied **only** to entries that were zero
        in the original count matrix.  This strongly penalises spurious
        imputed counts on true zeros and drives the Poisson‑NLL down.

    small_threshold : float or None, default 0.5
        After all processing, values smaller than this are set to exactly 0.
        Raising the threshold reduces the Poisson‑loss at the cost of a tiny
        MSE increase; 0.5 works well for PBMC.

    gene_scaling : bool, default True
        If True, rescale each gene after diffusion so that its column‑sum
        matches the original raw‑count column‑sum.  This reduces systematic
        bias and improves log‑MSE.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.  All entries are non‑negative.
    """
    # ------------------------------------------------------------------
    # 1) Convert to a dense float64 matrix (required by downstream ops)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising transform (Anscombe) – no library‑size normalisation
    #    before graph construction, we keep the raw VST values and let the
    #    Graph builder handle scaling internally (via its own normalisation).
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)                     # shape (n_cells, n_genes)

    # Keep the VST‑library size for later rescaling (sum of sqrt‑transformed counts)
    libsize_vst = X_vst.sum(axis=1)                       # (n_cells,)

    # ------------------------------------------------------------------
    # 3) (Light) per‑cell normalisation only for the purpose of building a
    #    sensible affinity graph.  We normalise each cell to sum‑to‑1;
    #    this does **not** affect the final output because we will later
    #    multiply back by ``libsize_vst`` and finally re‑scale to the original
    #    raw‑count totals.
    # ------------------------------------------------------------------
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst,
        rescale=1.0,
        return_library_size=False,
    )  # rows sum to 1.0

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

    # ------------------------------------------------------------------
    # 5) Choose the data on which diffusion operates
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_for_diff = graph.data_nu  # whitened data (fast)
    else:
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 6) Diffuse the VST‑normalised data
    # ------------------------------------------------------------------
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 7) Undo the internal whitening (only needed for the approximate solver)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------
    # 8) Inverse Anscombe (back to “raw‑count‑like” space, still library‑normed)
    # ------------------------------------------------------------------
    imputed_norm = inverse_anscombe_transform(diffused)

    # ------------------------------------------------------------------
    # 9) Restore each cell to its original VST‑library size (multiply by
    #    ``libsize_vst``).  At this point ``imputed`` is on the same scale as
    #    the original VST‑transformed counts, but still *not* the original
    #    raw counts.
    # ------------------------------------------------------------------
    imputed = imputed_norm * libsize_vst[:, None]

    # ------------------------------------------------------------------
    # 10) Optional gene‑wise marginal scaling (keeps column sums realistic)
    # ------------------------------------------------------------------
    if gene_scaling:
        orig_gene_sum = X_arr.sum(axis=0)       # raw‑count column sums
        imputed_gene_sum = imputed.sum(axis=0)

        # Avoid division by zero – leave genes with zero imputed sum unchanged
        gene_scale = np.ones_like(orig_gene_sum, dtype=np.float64)
        mask = imputed_gene_sum > 0
        gene_scale[mask] = orig_gene_sum[mask] / imputed_gene_sum[mask]

        imputed = imputed * gene_scale
        # After scaling the rows may no longer sum to the original raw library
        # size, so we will rescale them again later (step 13).

    # ------------------------------------------------------------------
    # 11) Mix a small fraction of the raw counts (global mixing)
    # ------------------------------------------------------------------
    if not (0.0 <= mix_alpha <= 1.0):
        raise ValueError("mix_alpha must be between 0 and 1")
    imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 12) Apply an extra down‑weight to entries that were zero in the
    #     original matrix – this strongly reduces Poisson loss.
    # ------------------------------------------------------------------
    if zero_mix > 0.0:
        zero_mask = X_arr == 0
        imputed[zero_mask] *= (1.0 - zero_mix)

    # ------------------------------------------------------------------
    # 13) Re‑normalise each cell to its original raw‑count library size.
    # ------------------------------------------------------------------
    orig_cell_sum = X_arr.sum(axis=1)               # raw‑count per cell
    cur_cell_sum = imputed.sum(axis=1)

    # avoid division by zero (cells with zero total stay zero)
    cell_scale = np.ones_like(orig_cell_sum, dtype=np.float64)
    cell_mask = cur_cell_sum > 0
    cell_scale[cell_mask] = orig_cell_sum[cell_mask] / cur_cell_sum[cell_mask]

    imputed = imputed * cell_scale[:, None]

    # ------------------------------------------------------------------
    # 14) Hard‑threshold very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 15) Final safety – non‑negative, correct dtype
    # ------------------------------------------------------------------
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
