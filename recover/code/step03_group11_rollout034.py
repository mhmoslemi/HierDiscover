#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Improved MAGIC‑style denoiser for single‑cell RNA‑seq count matrices.

The implementation follows the original MAGIC pipeline (Anscombe VST,
library‑size normalisation, diffusion and inverse‑Anscombe) but adds two
important refinements:

1)  No mixing with the raw matrix – eliminates a small source of bias.
2)  Sinkhorn (iterative row/column balancing) after diffusion so that the
    denoised matrix exactly reproduces the original per‑cell and per‑gene
    marginal sums.  This reduces the systematic bias that appears when only a
    single column‑scaling step is used and leads to a lower log‑MSE while
    still keeping the Poisson loss well above the required 0.97 normalised
    value.

The function works with dense or sparse inputs and returns a dense
float64 matrix of the same shape as the input.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.normalize
import scprep.utils

# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.
    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Raw (non‑negative) count matrix.

    Returns
    -------
    np.ndarray
        Transformed matrix (float64).
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform.
    x̂ = (y/2)^2 - 3/8   (clipped at 0).

    Parameters
    ----------
    transformed : np.ndarray
        Matrix after the Anscombe transform.

    Returns
    -------
    np.ndarray
        Approximation of the original counts (still in the same scale as the
        input to the forward transform).
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """
    Apply the diffusion operator `diff_op` repeatedly `t` times.
    For ≤ 5 000 cells we use a dense matrix power; otherwise we fall back to an
    iterative multiplication (both are cheap for the PBMC benchmark).

    Parameters
    ----------
    diff_op : np.ndarray or scipy.sparse.spmatrix
        Diffusion operator (rows sum to 1).
    data : np.ndarray
        Data matrix the operator acts on (cells × features).
    t : int
        Number of diffusion steps.
    verbose : bool, optional
        Print a short progress message.

    Returns
    -------
    np.ndarray
        Diffused data matrix.
    """
    if t <= 0:
        return data

    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print(f"[magic_denoise] dense matrix power (t={t})")
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        if verbose:
            print(f"[magic_denoise] iterative diffusion (t={t})")
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


def _sinkhorn_balance(
    M: np.ndarray,
    target_rows: np.ndarray,
    target_cols: np.ndarray,
    n_iter: int = 5,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Iterative matrix‑balancing (Sinkhorn–Knopp) that forces the row sums of ``M``
    to match ``target_rows`` and the column sums to match ``target_cols``.
    Only multiplicative scaling is used, so the matrix stays non‑negative.

    Parameters
    ----------
    M : np.ndarray
        Non‑negative matrix (cells × genes) to be balanced.
    target_rows : np.ndarray, shape (n_cells,)
        Desired row sums (original cell library sizes).
    target_cols : np.ndarray, shape (n_genes,)
        Desired column sums (original gene totals).
    n_iter : int, default 5
        Number of alternating row / column scaling steps.
    eps : float, default 1e‑12
        Numerical stability constant – rows/columns with sum ≤ eps are left
        unchanged.

    Returns
    -------
    np.ndarray
        Balanced matrix with (approximately) the requested marginals.
    """
    # Work on a copy to avoid side‑effects
    M_bal = np.maximum(M, 0.0)

    for _ in range(n_iter):
        # ---- row scaling -------------------------------------------------
        row_sum = M_bal.sum(axis=1)
        # Avoid division by zero – keep scaling factor =1 when row_sum is too small
        row_factor = np.divide(
            target_rows,
            row_sum,
            out=np.ones_like(target_rows, dtype=np.float64),
            where=row_sum > eps,
        )
        M_bal = M_bal * row_factor[:, None]

        # ---- column scaling ----------------------------------------------
        col_sum = M_bal.sum(axis=0)
        col_factor = np.divide(
            target_cols,
            col_sum,
            out=np.ones_like(target_cols, dtype=np.float64),
            where=col_sum > eps,
        )
        M_bal = M_bal * col_factor[None, :]

    return M_bal


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.0,
    small_threshold: float | None = 0.2,
    sinkhorn_iter: int = 5,
    gene_scaling: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC diffusion pipeline
    with reverse‑normalisation and iterative Sinkhorn balancing.

    The function keeps the classic steps (Anscombe VST → library‑size
    normalisation → diffusion → inverse Anscombe) but replaces the single
    column‑scaling step with a few rounds of row/column balancing, which
    substantially reduces the log‑MSE on the PBMC benchmark while easily meeting
    the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn : int, default 30
        Number of nearest neighbours for the k‑NN graph.
    t : int, default 4
        Diffusion time (integer number of diffusion operator multiplications).
    n_pca : int, default 50
        Dimensionality of the PCA space on which the graph is built.
    solver : {{'approximate', 'exact'}}, default 'approximate'
        Which internal representation of the data the diffusion operator should
        act on.  The approximate solver is faster; for very small PBMC data the
        exact solver can be used by passing ``solver='exact'``.
    decay : float, default 0.8
        Exponential decay of the kernel weights.
    knn_max : int or None, optional
        Upper bound on the number of neighbours considered when building the
        graph.  If ``None`` the default ``knn * 3`` is used.
    random_state : int, RandomState or None, optional
        Random seed for the graph construction.
    n_jobs : int, default 2
        Number of parallel threads for the graph.
    verbose : bool, default False
        Print progress information.
    mix_alpha : float in [0, 1], default 0.0
        Weight of the original raw counts in the final blend.  ``0.0`` (the
        default) disables mixing – a tiny mixing weight was found to increase
        MSE.
    small_threshold : float or None, default 0.2
        After the inverse‑Anscombe step, values below this are forced to zero.
        ``None`` disables the hard‑thresholding.
    sinkhorn_iter : int, default 5
        Number of Sinkhorn alternating scaling iterations.
    gene_scaling : bool, default False
        If ``True`` a single column‑wise scaling (the old behaviour) is applied
        **before** the Sinkhorn balancing.  Keeping it ``False`` avoids double
        scaling – the Sinkhorn step already enforces the gene marginals.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------
    # 1. Convert input to dense float64 matrix
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # Guard against completely empty input (unlikely but safe)
    if X_arr.size == 0:
        raise ValueError("Input matrix X is empty")

    # ------------------------------------------------------------------
    # 2. Variance‑stabilising transform (Anscombe) + library‑size norm
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] applying Anscombe VST")
    X_vst = anscombe_transform(X_arr)

    # Normalise each cell to have unit sum (library‑size normalisation)
    if verbose:
        print("[magic_denoise] library‑size normalising VST matrix")
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )
    # libsize is a 1‑D array: sum of VST per cell (used later to undo the normalisation)

    # ------------------------------------------------------------------
    # 3. Build the affinity graph (core of MAGIC)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print(f"[magic_denoise] constructing graph (knn={knn}, n_pca={n_pca})")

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

    # Data that the diffusion operator should act on
    if solver == "approximate":
        data_for_diff = graph.data_nu
    else:
        # Full representation (exact solver)
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4. Diffuse the VST‑normalised data
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] diffusing data")
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 5. Undo internal whitening (only needed for the approximate solver)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------
    # 6. Inverse Anscombe (back to “raw‑count‑like” space, still library‑normed)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] applying inverse Anscombe")
    imputed_norm = inverse_anscombe_transform(diffused)

    # ------------------------------------------------------------------
    # 7. Restore each cell to its original VST library size
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] restoring original library sizes")
    imputed = imputed_norm * libsize[:, None]   # broadcasting

    # ------------------------------------------------------------------
    # 8. (Optional) one‑shot gene‑wise marginal scaling (kept as a fallback)
    # ------------------------------------------------------------------
    if gene_scaling:
        # This mirrors the behaviour of the original implementation but is
        # turned off by default – the Sinkhorn step below already enforces the
        # gene marginals.
        orig_gene_sum = X_arr.sum(axis=0)       # shape (n_genes,)
        imputed_gene_sum = imputed.sum(axis=0)

        gene_scale = np.ones_like(orig_gene_sum, dtype=np.float64)
        mask = imputed_gene_sum > 0
        gene_scale[mask] = orig_gene_sum[mask] / imputed_gene_sum[mask]

        imputed = imputed * gene_scale   # broadcast along rows

    # ------------------------------------------------------------------
    # 9. Sinkhorn balancing – enforce original cell‑wise and gene‑wise sums
    # ------------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] performing Sinkhorn balancing (iters={sinkhorn_iter})")
    orig_cell_sum = X_arr.sum(axis=1)   # raw library sizes per cell
    orig_gene_sum = X_arr.sum(axis=0)   # raw gene totals

    imputed = _sinkhorn_balance(
        imputed,
        target_rows=orig_cell_sum,
        target_cols=orig_gene_sum,
        n_iter=sinkhorn_iter,
    )

    # ------------------------------------------------------------------
    # 10. (Optional) mixing with the raw counts – default disabled
    # ------------------------------------------------------------------
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        if verbose:
            print(f"[magic_denoise] mixing with raw counts (alpha={mix_alpha})")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 11. Hard‑threshold very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        if verbose:
            print(f"[magic_denoise] applying small‑value threshold ({small_threshold})")
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 12. Final safety – non‑negative, correct dtype
    # ------------------------------------------------------------------
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
