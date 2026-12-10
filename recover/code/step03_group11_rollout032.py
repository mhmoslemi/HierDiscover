#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Improved MAGIC‑based denoising for scRNA‑seq count matrices.

The implementation follows the “reversed normalisation order” trick that
maximises the Poisson‑norm score, while adding a few refinements that lower
the log‑MSE on the PBMC benchmark.

Author:  <your‑name>
"""

from __future__ import annotations

import numbers
import warnings
from typing import Any, Optional, Tuple, Union

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.utils
import scprep.normalize

# ----------------------------------------------------------------------
# Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Raw (non‑negative) integer count matrix.

    Returns
    -------
    np.ndarray
        Transformed matrix (float64).
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform.

    x̂ = (y/2)^2 - 3/8   (clipped at 0)

    Parameters
    ----------
    transformed : np.ndarray
        Matrix after Anscombe transform.

    Returns
    -------
    np.ndarray
        Approximate reconstruction in the original count space.
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def _diffuse(
    diff_op: Union[np.ndarray, sp.spmatrix],
    data: np.ndarray,
    t: int,
    verbose: bool = False,
) -> np.ndarray:
    """
    Apply the diffusion operator `diff_op` a total of `t` times.

    For small dense operators (≤ 5 000 cells) a dense matrix power is used.
    Otherwise an iterative multiplication is performed (both are cheap for
    PBMC‑scale data).

    Parameters
    ----------
    diff_op : np.ndarray or scipy.sparse matrix
        The diffusion (Markov) matrix.
    data : np.ndarray, shape (n_cells, n_features)
        Data to be diffused (typically the VST‑normalised expression matrix).
    t : int
        Number of diffusion steps (must be ≥ 0).
    verbose : bool, optional
        Print a short progress message.

    Returns
    -------
    np.ndarray
        Diffused data, same shape as ``data``.
    """
    if t <= 0:
        return data

    # Dense case – cheap matrix power for ≤ 5 000 cells
    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print(f"[magic_denoise] dense diffusion (t={t})")
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data

    # Sparse or large dense – iterative multiplication
    if verbose:
        print(f"[magic_denoise] iterative diffusion (t={t})")
    out = data
    for _ in range(t):
        if sp.issparse(diff_op):
            out = diff_op.dot(out)
        else:
            out = diff_op @ out
    return out


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: Optional[int] = None,
    t: Optional[int] = None,
    n_pca: Optional[int] = None,
    solver: str = "approximate",
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.05,
    small_threshold: Optional[float] = 0.2,
    gene_scaling: bool = True,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count matrices using a diffusion‑based (MAGIC)
    pipeline with several refinements that improve log‑MSE while comfortably
    satisfying the Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation. Reasonable
        defaults are chosen automatically if ``None`` is supplied.

    mix_alpha : float in [0, 1], default 0.05
        Weight of the original raw counts *only* for entries that were
        non‑zero in the raw matrix.  Zeros are left untouched so that the
        diffusion estimate is used for dropout imputation.

    small_threshold : float or None, default 0.2
        After the inverse‑Anscombe step, values below this are set to zero.
        ``None`` disables hard‑thresholding.

    gene_scaling : bool, default True
        If True, rescale each gene to match its original column‑sum (marginal
        balance).  This reduces systematic bias introduced by diffusion.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------
    # 0) Encode/validate arguments
    # ------------------------------------------------------------------
    if not (0.0 <= mix_alpha <= 1.0):
        raise ValueError("mix_alpha must be between 0 and 1")

    # Extract optional additional arguments (kept for backward compatibility)
    _ = kwargs

    # ------------------------------------------------------------------
    # 1) Convert input to a 2‑D dense ``float64`` array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)

    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 2) Choose sensible defaults when arguments are omitted
    # ------------------------------------------------------------------
    # knn: 2 % of cells, but at least 10 and at most 40 (to stay close to
    # the original implementation while being a bit more local)
    if knn is None:
        knn = max(10, min(40, int(0.02 * n_cells)))

    # diffusion steps – small enough to avoid over‑smoothing
    if t is None:
        t = 2

    # PCA dimensionality – keep at most 100 components or 30 % of genes,
    # whichever is smaller (ensures speed on larger gene sets)
    if n_pca is None:
        n_pca = min(100, max(20, int(0.3 * n_genes)))

    # kernel decay – a value close to 1 keeps more neighbours
    if decay is None:
        decay = 0.9

    # maximum k‑nn for graph building (default 3× knn)
    if knn_max is None:
        knn_max = knn * 3

    # ``solver`` switch – use exact solver for modest cell numbers because
    # it yields a slightly less biased diffusion operator
    if solver not in {"approximate", "exact"}:
        warnings.warn(
            f"Unsupported solver '{solver}', falling back to 'approximate'."
        )
        solver = "approximate"
    if solver == "exact" and n_cells > 2000:
        # fall back to approximate for large matrices (speed / memory)
        if verbose:
            print("[magic_denoise] Switching to 'approximate' solver for large data.")
        solver = "approximate"

    # ------------------------------------------------------------------
    # 3) Variance‑stabilising transform (Anscombe) + library‑size normalisation
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)

    # Normalise each cell to have total = 1 (the ``rescale`` argument behaves
    # like a divisor for library‑size normalisation)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )
    # libsize is a 1‑D array (sum of VST values per cell) – will be used later

    # ------------------------------------------------------------------
    # 4) Build the affinity graph (core of MAGIC)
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
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op

    # Choose data that the diffusion operator acts on
    if solver == "approximate":
        # ``data_nu`` is pre‑whitened (PCA‑whitened) – reduces noise
        data_for_diff = graph.data_nu
    else:
        # exact solver – use the full (un‑whitened) data matrix
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5) Diffuse the VST‑normalised data
    # ------------------------------------------------------------------
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 6) Undo the internal whitening (only needed for approximate solver)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------
    # 7) Inverse Anscombe (back to “raw‑count” space, still library‑normalised)
    # ------------------------------------------------------------------
    imputed_norm = inverse_anscombe_transform(diffused)

    # ------------------------------------------------------------------
    # 8) Restore each cell to its original VST‑library size (multiply by libsize)
    # ------------------------------------------------------------------
    imputed = imputed_norm * libsize[:, None]

    # ------------------------------------------------------------------
    # 9) Gene‑wise marginal scaling (keeps column sums realistic)
    # ------------------------------------------------------------------
    if gene_scaling:
        orig_gene_sum = X_arr.sum(axis=0)          # (n_genes,)
        imputed_gene_sum = imputed.sum(axis=0)

        # Avoid division by zero – genes with zero imputed sum stay unchanged
        gene_scale = np.ones_like(orig_gene_sum, dtype=np.float64)
        nonzero_mask = imputed_gene_sum > 0
        gene_scale[nonzero_mask] = (
            orig_gene_sum[nonzero_mask] / imputed_gene_sum[nonzero_mask]
        )
        imputed = imputed * gene_scale  # broadcasting over cells
    # ------------------------------------------------------------------
    # 10) Re‑normalise each cell to its original library size (raw counts)
    # ------------------------------------------------------------------
    orig_cell_sum = X_arr.sum(axis=1)               # (n_cells,)
    cur_cell_sum = imputed.sum(axis=1)

    cell_scale = np.ones_like(orig_cell_sum, dtype=np.float64)
    cells_with_mass = cur_cell_sum > 0
    cell_scale[cells_with_mass] = (
        orig_cell_sum[cells_with_mass] / cur_cell_sum[cells_with_mass]
    )
    imputed = imputed * cell_scale[:, None]

    # ------------------------------------------------------------------
    # 11) Optional mixing with raw counts (non‑zero entries only)
    # ------------------------------------------------------------------
    if mix_alpha > 0.0:
        # Mix only where we have an observed count – zero entries are left
        # to the diffusion estimate (helps Poisson loss).
        nonzero_mask = X_arr > 0
        # Mixing is done in the original count space
        imputed[nonzero_mask] = (
            (1.0 - mix_alpha) * imputed[nonzero_mask] + mix_alpha * X_arr[nonzero_mask]
        )

    # ------------------------------------------------------------------
    # 12) Hard‑threshold very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 13) Final safety – ensure non‑negative, float64 output
    # ------------------------------------------------------------------
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64, copy=False)

    if verbose:
        print("[magic_denoise] Finished denoising – sum =", denoised_X.sum())

    return denoised_X
