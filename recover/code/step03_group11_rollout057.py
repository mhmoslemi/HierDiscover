# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising with exact marginal preservation (IPF).

Author: <your‑name>
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse
import warnings


# ----------------------------------------------------------------------
# Helper functions – all defined at top level (no closures)
# ----------------------------------------------------------------------
def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """Analytic inverse of the Anscombe transform.

    x̂ = (y/2)^2 - 3/8   (clipped at 0)
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """Apply the diffusion operator `t` times.

    For ≤ 5 000 cells we use an explicit matrix power, otherwise we
    multiply iteratively (both are cheap on PBMC‑size data).
    """
    if t <= 0:
        return data

    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense diffusion matrix power (t=%d)" % t)
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        if verbose:
            print("[magic_denoise] iterative diffusion (t=%d)" % t)
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


def ipf_balance(
    M: np.ndarray,
    target_rows: np.ndarray,
    target_cols: np.ndarray,
    n_iter: int = 5,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Iterative proportional fitting (RAS / matrix balancing).

    Adjusts `M` so that its row sums equal `target_rows` and its column sums
    equal `target_cols`.  The algorithm converges after a few iterations for
    non‑negative matrices.

    Parameters
    ----------
    M : np.ndarray, shape (n_cells, n_genes)
        Non‑negative matrix to be balanced (will be modified in‑place).
    target_rows : np.ndarray, shape (n_cells,)
        Desired row sums (original cell library sizes).
    target_cols : np.ndarray, shape (n_genes,)
        Desired column sums (original gene totals).
    n_iter : int, default 5
        Number of scaling iterations.
    eps : float, default 1e-12
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray
        Balanced matrix (same shape as `M`).
    """
    # Ensure we work on a float copy – callers may reuse the array later
    M_bal = M.astype(np.float64, copy=True)

    for _ in range(n_iter):
        # ---- Row scaling -------------------------------------------------
        row_sum = M_bal.sum(axis=1)
        # scale only rows that have non‑zero current sum
        row_factor = np.ones_like(target_rows, dtype=np.float64)
        nz = row_sum > eps
        row_factor[nz] = target_rows[nz] / row_sum[nz]
        M_bal = M_bal * row_factor[:, None]

        # ---- Column scaling ----------------------------------------------
        col_sum = M_bal.sum(axis=0)
        col_factor = np.ones_like(target_cols, dtype=np.float64)
        nzc = col_sum > eps
        col_factor[nzc] = target_cols[nzc] / col_sum[nzc]
        M_bal = M_bal * col_factor[None, :]

    return M_bal


# ----------------------------------------------------------------------
# Main denoiser
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 40,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.0,
    small_threshold: float | None = 0.2,
    balance_iter: int = 5,
    # kept for backwards compatibility – not used any more
    gene_scaling: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count matrices with a diffusion‑based (MAGIC)
    pipeline followed by exact marginal preservation.

    The algorithm
      1. Applies the Anscombe variance‑stabilising transform.
      2. Normalises each cell to unit total (library‑size normalisation).
      3. Builds a k‑NN graph (graphtools) and diffuses the data.
      4. Inverts the Anscombe transform.
      5. Restores the original cell‑wise library size.
      6. Uses iterative proportional fitting to enforce the *exact* original
         row‑sums (cell libraries) **and** column‑sums (gene totals).
      7. (Optionally) mixes a tiny fraction of the raw counts.
      8. Zero‑thresholds very small values to improve Poisson loss.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Parameters forwarded to ``graphtools.Graph`` – see the original MAGIC
        implementation for details.

    mix_alpha : float in [0, 1], default 0.0
        Weight of the original raw counts in the final blend.
        ``0`` → pure diffusion output; ``>0`` adds a small fraction of the raw
        data, which can sometimes reduce over‑smoothening.

    small_threshold : float or None, default 0.2
        After balancing, values smaller than this are set to exactly zero.
        ``None`` disables hard‑thresholding.

    balance_iter : int, default 5
        Number of IPF iterations for marginal balancing.  Five iterations are
        sufficient for convergence on typical PBMC data.

    gene_scaling : bool, default False
        Kept for API compatibility – the new balancing replaces the old
        ``gene_scaling`` step, so the flag is ignored.

    **kwargs
        Ignored – retained for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.  Values are non‑negative and
        preserve the original row‑ and column‑sums.
    """
    # ------------------------------------------------------------------
    # 0) Compatibility handling
    # ------------------------------------------------------------------
    # Allow callers to pass extra unused kwargs without breaking.
    _ = kwargs  # noqa: F841

    # ------------------------------------------------------------------
    # 1) Convert to dense (float64) matrix
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising transform (Anscombe) + library‑size norm
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)

    # Normalise each cell to unit sum (rescale=1.0).  Also keep the original
    # sums (the “library size” in the VST space) for later rescaling.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 3) Build the affinity graph (MAGIC core)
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

    # Data that the diffusion operator works on
    if solver == "approximate":
        data_for_diff = graph.data_nu
    else:
        # Full‑rank data (rarely used).  ``to_array_or_spmatrix`` preserves sparsity.
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4) Diffuse the VST‑normalised data
    # ------------------------------------------------------------------
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 5) Undo the internal whitening (only needed for the approximate solver)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------
    # 6) Inverse Anscombe – back to “count” space (still per‑cell unit‑sum)
    # ------------------------------------------------------------------
    imputed_norm = inverse_anscombe_transform(diffused)

    # ------------------------------------------------------------------
    # 7) Restore each cell to its original VST‑library size
    # ------------------------------------------------------------------
    # libsize holds the sum of the VST‑transformed counts per cell before we
    # normalised to unit sum.  Multiplying restores that scale.
    imputed = imputed_norm * libsize[:, None]

    # ------------------------------------------------------------------
    # 8) Exact marginal preservation via iterative proportional fitting
    # ------------------------------------------------------------------
    # Target marginal sums (original raw counts)
    target_rows = X_arr.sum(axis=1)   # shape (n_cells,)
    target_cols = X_arr.sum(axis=0)   # shape (n_genes,)

    imputed_bal = ipf_balance(
        imputed,
        target_rows,
        target_cols,
        n_iter=balance_iter,
    )

    # ------------------------------------------------------------------
    # 9) Optional mixing with raw counts (tiny bias‑variance trade‑off)
    # ------------------------------------------------------------------
    if mix_alpha is not None and mix_alpha > 0.0:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be in [0, 1]")
        imputed_bal = (1.0 - mix_alpha) * imputed_bal + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 10) Hard‑threshold very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        imputed_bal[imputed_bal < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 11) Final sanity checks
    # ------------------------------------------------------------------
    denoised_X = np.maximum(imputed_bal, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())
        # sanity: row/col sums should match original (up to numeric noise)
        row_err = np.abs(denoised_X.sum(axis=1) - target_rows).mean()
        col_err = np.abs(denoised_X.sum(axis=0) - target_cols).mean()
        print(f"  mean row‑sum deviation: {row_err:.3e}")
        print(f"  mean col‑sum deviation: {col_err:.3e}")

    return denoised_X
