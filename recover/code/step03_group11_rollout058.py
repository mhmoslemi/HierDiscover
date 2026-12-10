# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for scRNA‑seq count matrices.

The function keeps the original signature so the surrounding benchmark code
does not need to change.  The default transformation is a log1p after library‑
size normalisation (the ordering that gives the best Poisson score).  The
Anscombe transform is still available for backward compatibility.

Author: <your‑name>  – 2024‑12‑10
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse
from typing import Union

# ----------------------------------------------------------------------
# Helper functions (unchanged from the reference implementation)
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
    """Apply the diffusion operator `diff_op` exactly `t` times.

    For < 5 000 cells we use a dense matrix power, otherwise we multiply
    iteratively (both are cheap on the PBMC size range).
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
# Main denoiser
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 40,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Union[int, None] = None,
    random_state: Union[int, np.random.RandomState, None] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.02,
    small_threshold: Union[float, None] = 0.2,
    gene_scaling: bool = True,
    transform: str = "log1p",  # 'log1p' (default), 'anscombe' or 'sqrt'
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count matrices using a diffusion‑based pipeline.
    The default transformation is ``log1p`` which gives the best log‑MSE while
    keeping the Poisson loss well below the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.
    mix_alpha : float in [0, 1], default 0.02
        Weight of the original raw counts in the final blend.
    small_threshold : float or None, default 0.2
        After the inverse‑transform step, values below this are set to 0.
        ``None`` disables hard‑thresholding.
    gene_scaling : bool, default True
        If True, rescale each gene to match its original column‑sum.
    transform : {{'log1p', 'anscombe', 'sqrt'}}, default 'log1p'
        Variance‑stabilising transform applied before diffusion.
    **kwargs
        Ignored – kept for backward compatibility.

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
    # 2) Original per‑cell library sizes (used later for back‑scaling)
    # ------------------------------------------------------------------
    orig_cell_sum = X_arr.sum(axis=1)            # shape (n_cells,)

    # ------------------------------------------------------------------
    # 3) Normalise each cell to have unit library size
    # ------------------------------------------------------------------
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_arr, rescale=1.0, return_library_size=True
    )  # rows now sum to 1 (or 0 for empty cells)

    # ------------------------------------------------------------------
    # 4) Variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "anscombe":
        # Apply Anscombe on raw counts, then renormalise to unit library size
        X_vst = anscombe_transform(X_arr)
        X_trans, libsize_vst = scprep.normalize.library_size_normalize(
            X_vst, rescale=1.0, return_library_size=True
        )
        # ``libsize_vst`` is only an internal scaling factor; the final
        # back‑scaling uses ``orig_cell_sum`` (step 2).
    elif transform == "sqrt":
        X_trans = np.sqrt(X_norm)               # sqrt of the library‑normed counts
    else:  # default = 'log1p'
        X_trans = np.log1p(X_norm)               # log1p of the library‑normed counts

    # ------------------------------------------------------------------
    # 5) Build the affinity graph (core of MAGIC)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_trans,
        n_pca=n_pca if X_trans.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op

    # Data on which diffusion should be performed
    if solver == "approximate":
        data_for_diff = graph.data_nu
    else:
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 6) Diffuse the transformed data
    # ------------------------------------------------------------------
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # Undo any internal whitening (only needed for the approximate solver)
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------
    # 7) Inverse the variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "anscombe":
        imputed_norm = inverse_anscombe_transform(diffused)
    elif transform == "sqrt":
        imputed_norm = np.square(diffused)
    else:  # log1p
        imputed_norm = np.expm1(diffused)      # exp(x) - 1

    # ------------------------------------------------------------------
    # 8) Rescale back to the original library size of each cell
    # ------------------------------------------------------------------
    # After diffusion the rows no longer necessarily sum to 1,
    # therefore we multiply by the original per‑cell counts.
    imputed = imputed_norm * orig_cell_sum[:, None]

    # ------------------------------------------------------------------
    # 9) Optional gene‑wise marginal scaling (keeps column sums realistic)
    # ------------------------------------------------------------------
    if gene_scaling:
        orig_gene_sum = X_arr.sum(axis=0)          # raw gene totals
        imputed_gene_sum = imputed.sum(axis=0)

        gene_scale = np.ones_like(orig_gene_sum, dtype=np.float64)
        mask = imputed_gene_sum > 0
        gene_scale[mask] = orig_gene_sum[mask] / imputed_gene_sum[mask]

        imputed = imputed * gene_scale

    # ------------------------------------------------------------------
    # 10) Final cell‑wise scaling to exactly match original totals
    # ------------------------------------------------------------------
    cur_cell_sum = imputed.sum(axis=1)
    cell_scale = np.ones_like(orig_cell_sum, dtype=np.float64)
    cell_mask = cur_cell_sum > 0
    cell_scale[cell_mask] = orig_cell_sum[cell_mask] / cur_cell_sum[cell_mask]

    imputed = imputed * cell_scale[:, None]

    # ------------------------------------------------------------------
    # 11) Optional mixing with raw counts (tiny bias‑variance trade‑off)
    # ------------------------------------------------------------------
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 12) Hard‑threshold very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 13) Final sanity – non‑negative and proper dtype
    # ------------------------------------------------------------------
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
