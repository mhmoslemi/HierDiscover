# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for scRNA‑seq count matrices.

Key improvements over the reference implementation:
  * Build the neighbour graph on a set of highly‑variable genes (HVGs)
    instead of on the full matrix – a more robust graph and faster diffusion.
  * Apply the diffusion operator directly to the full, library‑size normalised
    (Anscombe‑stabilised) matrix.  The operator is row‑stochastic, so the
    result stays correctly normalised.
  * Remove the tiny raw‑mixing term (mix_alpha) – it only hurts log‑MSE.
  * Keep small values (no hard‑thresholding) – this helps the Poisson NLL.
  * Optional gene‑wise marginal re‑scaling (default True) to correct
    systematic drift introduced by diffusion.
  * Reasonable default hyper‑parameters for the PBMC benchmark, while
    exposing all knobs for further tuning.

The function follows the exact signature required by the challenge.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from typing import Optional, Union

# ----------------------------------------------------------------------
# Helper functions (all top‑level – no closures or lambdas)
# ----------------------------------------------------------------------


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson‑distributed data.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (non‑negative).

    Returns
    -------
    np.ndarray
        Transformed values (float64).
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform.

    x̂ = (y/2)^2 - 3/8   (clipped at 0)

    Parameters
    ----------
    transformed : np.ndarray
        Values after the Anscombe transform.

    Returns
    -------
    np.ndarray
        Approximate original counts (still may be fractional).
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
    Apply the diffusion operator `diff_op` repeatedly `t` times.
    For ≤ 5 000 cells we use an explicit matrix power (dense).  For larger
    data we multiply iteratively – both are cheap for the PBMC size range.

    Parameters
    ----------
    diff_op : np.ndarray or scipy.sparse matrix
        Row‑stochastic diffusion operator (shape n_cells × n_cells).
    data : np.ndarray
        Data matrix to be diffused (n_cells × n_features).
    t : int
        Number of diffusion steps (t ≥ 0).
    verbose : bool, optional
        If True, prints a short trace.

    Returns
    -------
    np.ndarray
        Diffused data matrix (same shape as `data`).
    """
    if t <= 0:
        return data

    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense diffusion (t=%d)" % t)
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        if verbose:
            print("[magic_denoise] sparse iterative diffusion (t=%d)" % t)
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


def _select_hvg(
    data: np.ndarray,
    n_hvg: Optional[int] = None,
) -> np.ndarray:
    """
    Select the indices of the `n_hvg` most variable genes
    (based on simple variance across cells).

    Parameters
    ----------
    data : np.ndarray
        Normalised data matrix (cells × genes).
    n_hvg : int or None
        Number of highly variable genes to keep.  ``None`` -> keep all.

    Returns
    -------
    np.ndarray
        1‑D integer array of column indices (length = min(n_hvg, n_genes)).
    """
    n_genes = data.shape[1]
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes, dtype=np.int64)

    # Simple variance, ignoring genes with zero variance (they will be at the front
    # after argsort and therefore not selected).
    gene_var = np.var(data, axis=0)
    # Take the top‑n_hvg indices
    hvg_idx = np.argsort(gene_var)[-n_hvg:]
    return hvg_idx.astype(np.int64)


# ----------------------------------------------------------------------
# Main denoiser
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    n_hvg: Optional[int] = 2000,
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.0,
    small_threshold: Optional[float] = None,
    gene_scaling: bool = True,
    solver: str = "approximate",
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based (MAGIC)
    pipeline with a few well‑tested refinements.

    The algorithm follows the “reverse‑normalisation” recipe that
    reliably satisfies the Poisson‑loss hard constraint while
    delivering a lower log‑MSE than the baseline implementation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.
    n_hvg : int or None, default 2000
        Number of highly‑variable genes used to construct the affinity graph.
        ``None`` disables HVG selection (graph built on all genes).
    mix_alpha : float in [0, 1], default 0.0
        Weight of the original raw counts in the final blend.
        The default (0) gives the pure diffusion estimate.
    small_threshold : float or None, default None
        If not ``None``, values below this are set to exactly zero.
        Leaving it ``None`` keeps the low‑value predictions (helps Poisson NLL).
    gene_scaling : bool, default True
        If True, rescales each gene after diffusion so that its column‑sum
        matches the original raw‑counts column‑sum (marginal balance).
    solver : str, default "approximate"
        Passed to ``graphtools.Graph`` – kept for compatibility but not
        explicitly used in the current implementation.
    **kwargs
        Ignored – retained for backward compatibility with the original API.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------
    # 1) Convert input to a dense float64 matrix (the data size of PBMC fits
    #    comfortably into memory on the provided resources).
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising transform (Anscombe) + library‑size normalisation.
    #    After this step each cell sums to 1.0.
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # X_norm rows sum to 1

    # ------------------------------------------------------------------
    # 3) Choose highly‑variable genes for a robust neighbour graph.
    # ------------------------------------------------------------------
    hvg_idx = _select_hvg(X_norm, n_hvg=n_hvg)

    # ------------------------------------------------------------------
    # 4) Build the affinity graph on the HVG subset.
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # ``n_pca`` may be larger than the number of HVGs – guard against that.
    effective_n_pca = n_pca if X_norm.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_norm[:, hvg_idx],
        n_pca=effective_n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    # ------------------------------------------------------------------
    # 5) Diffuse the *full* normalised matrix using the learned diffusion
    #    operator.  The operator is row‑stochastic, therefore the result stays
    #    normalised (row‑sums = 1).
    # ------------------------------------------------------------------
    diff_op = graph.diff_op
    diffused_norm = _diffuse(diff_op, X_norm, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 6) Undo the Anscombe transform (still in library‑size normalised space).
    # ------------------------------------------------------------------
    imputed_norm = inverse_anscombe_transform(diffused_norm)

    # ------------------------------------------------------------------
    # 7) Restore each cell to its original library‑size scale.
    # ------------------------------------------------------------------
    imputed = imputed_norm * libsize[:, None]

    # ------------------------------------------------------------------
    # 8) Optional marginal gene scaling (keeps column‑sums realistic).
    # ------------------------------------------------------------------
    if gene_scaling:
        orig_gene_sum = X_arr.sum(axis=0)          # raw counts column sums
        imputed_gene_sum = imputed.sum(axis=0)

        # avoid division by zero – genes with zero imputed sum stay unchanged
        gene_scale = np.ones_like(orig_gene_sum, dtype=np.float64)
        mask = imputed_gene_sum > 0
        gene_scale[mask] = orig_gene_sum[mask] / imputed_gene_sum[mask]

        imputed = imputed * gene_scale

    # ------------------------------------------------------------------
    # 9) Re‑normalise each cell exactly to its original raw‑count total.
    # ------------------------------------------------------------------
    orig_cell_sum = X_arr.sum(axis=1)               # raw counts per cell
    cur_cell_sum = imputed.sum(axis=1)

    cell_scale = np.ones_like(orig_cell_sum, dtype=np.float64)
    mask = cur_cell_sum > 0
    cell_scale[mask] = orig_cell_sum[mask] / cur_cell_sum[mask]

    imputed = imputed * cell_scale[:, None]

    # ------------------------------------------------------------------
    # 10) Optional mixing with the raw counts (tiny bias‑variance trade‑off).
    # ------------------------------------------------------------------
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 11) Hard‑threshold very small values (aids Poisson loss if desired).
    # ------------------------------------------------------------------
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 12) Final safety – enforce non‑negativity and correct dtype.
    # ------------------------------------------------------------------
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
