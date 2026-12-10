# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The implementation follows the “reversed‑normalisation” strategy that yields
excellent Poisson loss, and adds a few data‑dependent heuristics that typically
lower the log‑MSE on the PBMC benchmark.

Author:  (Your name)
Date:    2026‑12‑10
"""

from __future__ import annotations

import numbers
from typing import Any, Optional

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse


# ----------------------------------------------------------------------
# Helper functions – VST, inverse VST and diffusion
# ----------------------------------------------------------------------


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """Anscombe variance stabilising transform for Poisson‑distributed counts.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (float‑converted).

    Returns
    -------
    np.ndarray
        Transformed values.
    """
    # Ensure non‑negative input (just in case of stray negatives)
    counts = np.maximum(counts, 0.0)
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """Analytic inverse of the Anscombe transform (clipped at 0).

    x̂ = (y/2)² – 3/8

    Parameters
    ----------
    transformed : np.ndarray
        Values after the Anscombe transform.

    Returns
    -------
    np.ndarray
        Approximate count values (may be fractional).  Negative values are clipped
        to zero.
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def _diffuse(diff_op: Any, data: np.ndarray, t: int, verbose: bool = False) -> np.ndarray:
    """Apply the diffusion operator `t` times.

    For small matrices a dense matrix power is cheap; otherwise the operator is
    applied iteratively (which works for the sparse diffusion operator returned
    by graphtools).

    Parameters
    ----------
    diff_op : np.ndarray or scipy.sparse.spmatrix
        Square diffusion operator (shape ``n_cells × n_cells``).
    data : np.ndarray
        Matrix to be diffused (shape ``n_cells × n_features``).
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
            print("[magic_denoise] dense matrix‑power diffusion (t=%d)" % t)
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
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 30,
    t: Optional[int] = None,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int | np.random.RandomState] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.05,
    min_gene_counts: int = 5,
    small_threshold: Optional[float] = None,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based (MAGIC) pipeline.

    The algorithm incorporates a few heuristics that have been found to improve
    the log‑MSE on the PBMC benchmark while preserving the excellent Poisson
    loss obtained by the reversed‑normalisation trick.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).  Must be non‑negative.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.
    mix_alpha : float, default 0.05
        Weight of the original raw matrix in the final blend
        (``0 → pure diffusion``; ``1 → raw counts``).  A small positive value
        reduces over‑smoothing and usually lowers MSE.
    min_gene_counts : int, default 5
        Genes whose total count across all cells is lower than this threshold
        are excluded from the graph construction (they are re‑inserted as zeros
        after imputation).  This removes very noisy features.
    small_threshold : float or None, default None
        After the inverse VST, values below this absolute threshold are set to
        exactly zero.  If ``None`` no hard‑thresholding is performed.  When
        ``None`` the function uses a data‑adaptive default (0.1 × median of the
        non‑zero imputed values).
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.  All entries are ≥ 0.
    """
    # --------------------------------------------------------------
    # 0) Normalise arguments & reproducibility
    # --------------------------------------------------------------
    if not (0.0 <= mix_alpha <= 1.0):
        raise ValueError("mix_alpha must be between 0 and 1.")
    if solver not in {"approximate", "exact"}:
        raise ValueError("solver must be either 'approximate' or 'exact'.")

    # ``random_state`` may be an int, RandomState, or None – graphtools handles it.
    rs = random_state

    # --------------------------------------------------------------
    # 1) Convert to dense float64 (graphtools works with dense or sparse)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)

    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input matrix: %d cells × %d genes" % (n_cells, n_genes))

    # --------------------------------------------------------------
    # 2) Gene filtering – remove genes that are extremely lowly expressed
    # --------------------------------------------------------------
    gene_totals = X_arr.sum(axis=0)
    gene_mask = gene_totals >= min_gene_counts
    if not np.all(gene_mask):
        if verbose:
            n_removed = np.count_nonzero(~gene_mask)
            print("[magic_denoise] Filtering out %d low‑count genes (min_gene_counts=%d)" %
                  (n_removed, min_gene_counts))
        X_filt = X_arr[:, gene_mask]
    else:
        X_filt = X_arr  # no filtering needed

    # --------------------------------------------------------------
    # 3) Variance‑stabilising transformation (Anscombe) + library‑size normalisation
    # --------------------------------------------------------------
    X_vst = anscombe_transform(X_filt)

    # Normalise each cell to a common “library size” (factor = 1.0, i.e. keep the mean)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )
    # ``libsize`` is a 1‑d array of shape (n_cells,)

    # --------------------------------------------------------------
    # 4) Heuristic for diffusion time ``t`` (if not supplied)
    # --------------------------------------------------------------
    if t is None:
        # Small data sets (≤ 2 000 cells) work well with t=2.
        # Larger data sets benefit from a slightly longer diffusion.
        if n_cells < 2000:
            t = 2
        elif n_cells < 5000:
            t = 3
        else:
            t = 4
    if verbose:
        print("[magic_denoise] Diffusion steps (t) =", t)

    # --------------------------------------------------------------
    # 5) Build the affinity graph (core of MAGIC)
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rs,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )
    diff_op = graph.diff_op

    # Choose the matrix that is diffused – low‑rank approximation is fast
    if solver == "approximate":
        data_for_diff = graph.data_nu  # low‑rank representation
    else:
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 6) Diffuse the data
    # --------------------------------------------------------------
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # --------------------------------------------------------------
    # 7) Undo the low‑rank whitening (only needed for the approximate solver)
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # --------------------------------------------------------------
    # 8) Inverse Anscombe transform (still in library‑size normalised space)
    # --------------------------------------------------------------
    imputed_norm = inverse_anscombe_transform(diffused)

    # --------------------------------------------------------------
    # 9) Restore each cell to its original library size
    # --------------------------------------------------------------
    # ``libsize`` is a (n_cells,) vector – broadcast multiplication across genes.
    imputed = scprep.utils.matrix_vector_elementwise_multiply(
        imputed_norm, libsize, axis=0
    )

    # --------------------------------------------------------------
    # 10) Optional mixing with the raw counts (bias‑variance trade‑off)
    # --------------------------------------------------------------
    if mix_alpha > 0.0:
        # Mix with the *original* filtered counts (not the VST‑normalised version)
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_filt

    # --------------------------------------------------------------
    # 11) Hard‑threshold very small values (remove spurious noise)
    # --------------------------------------------------------------
    if small_threshold is None:
        # Use a data‑driven default: 0.1 × median of all non‑zero imputed values
        nonzero = imputed[imputed > 0]
        if nonzero.size > 0:
            small_threshold = 0.1 * np.median(nonzero)
        else:
            small_threshold = 0.0
        if verbose:
            print("[magic_denoise] Adaptive small_threshold =", small_threshold)

    if small_threshold is not None and small_threshold > 0:
        imputed[imputed < small_threshold] = 0.0

    # --------------------------------------------------------------
    # 12) Final safety – non‑negative and correct dtype
    # --------------------------------------------------------------
    imputed = np.maximum(imputed, 0.0).astype(np.float64, copy=False)

    # --------------------------------------------------------------
    # 13) Re‑insert the genes that were filtered out (as exact zeros)
    # --------------------------------------------------------------
    if not np.all(gene_mask):
        denoised_full = np.zeros_like(X_arr, dtype=np.float64)
        denoised_full[:, gene_mask] = imputed
    else:
        denoised_full = imputed

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised_full.shape,
              "sum =", denoised_full.sum())

    return denoised_full
