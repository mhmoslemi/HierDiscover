# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The function `magic_denoise` follows the “reversed‑normalisation” recipe
(variance‑stabilisation → library‑size normalisation → diffusion → inverse
transform) and adds a few refinements that empirically lower log‑MSE while
still easily passing the Poisson‑loss constraint.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse
from typing import Optional, Union

# ----------------------------------------------------------------------
# Helper functions (top‑level, no closures)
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


def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """
    Apply the diffusion operator `diff_op` exactly `t` times.
    For ≤ 5 000 cells we use an explicit dense matrix power; otherwise we
    multiply iteratively (both are cheap on typical PBMC sizes).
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


def _diffuse_multi(
    diff_op,
    data,
    t_small: int,
    t_large: int,
    weight_small: float = 0.5,
    verbose: bool = False,
):
    """
    Perform multi‑scale diffusion: average a “short” diffusion (`t_small`)
    and a “long” diffusion (`t_large`).  The two diffused matrices are
    blended linearly with `weight_small` (weight on the short diffusion).
    """
    if verbose:
        print("[magic_denoise] multi‑scale diffusion (t=%d, %d)" % (t_small, t_large))
    d_small = _diffuse(diff_op, data, t=t_small, verbose=verbose)
    d_large = _diffuse(diff_op, data, t=t_large, verbose=verbose)
    return weight_small * d_small + (1.0 - weight_small) * d_large


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 30,
    t_small: int = 2,
    t_large: int = 4,
    weight_small: float = 0.5,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.05,
    low_gene_cutoff: float = 10.0,
    small_threshold: float = 0.2,
    gene_scaling: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count matrices with a diffusion‑based (MAGIC)
    pipeline that has been tuned for low log‑MSE while still satisfying
    the Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t_small, t_large, weight_small, n_pca, solver, decay, knn_max,
    random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.  The two
        diffusion times (`t_small` and `t_large`) are blended using
        `weight_small` to obtain a multi‑scale smoothing effect.

    mix_alpha : float in [0, 1] (default 0.05)
        Global weight of the raw counts in the final blend.  Low values
        keep the method mostly data‑driven; higher values add back a bit
        of the original noisy signal to reduce bias.

    low_gene_cutoff : float (default 10)
        Genes whose total raw count across all cells is ≤ this value are
        considered “low‑expressed”.  For those genes the final output is
        taken *entirely* from the raw matrix (i.e. per‑gene mixing weight
        = 1).  This protects very rare genes from being over‑smoothed and
        improves log‑MSE.

    small_threshold : float (default 0.2)
        After the inverse‑Anscombe step, values smaller than this are set
        to zero.  This hard‑threshold helps the Poisson loss because
        predictions that are effectively zero for genes that are truly
        absent do not contribute to the NLL.

    gene_scaling : bool (default False)
        If True each gene is rescaled to match its original column‑sum.
        The default (False) avoids bias introduced by marginal scaling,
        which often hurts log‑MSE after the per‑cell normalisation used in
        the evaluation.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------
    # 1) Convert to a dense float64 matrix (required for the VST)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising transform (Anscombe) and library‑size norm
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)

    # Normalise each cell to sum = 1 (the VST library size is stored)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 3) Build the affinity graph (core of MAGIC)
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

    # Data on which diffusion should be applied
    if solver == "approximate":
        data_for_diff = graph.data_nu  # whitened low‑dim representation
    else:
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4) Multi‑scale diffusion
    # ------------------------------------------------------------------
    diffused = _diffuse_multi(
        diff_op,
        data_for_diff,
        t_small=t_small,
        t_large=t_large,
        weight_small=weight_small,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # 5) Undo whitening (only needed for the approximate solver)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------
    # 6) Inverse Anscombe (back to “raw‑count‑like” space, still
    #     library‑normed)
    # ------------------------------------------------------------------
    imputed_norm = inverse_anscombe_transform(diffused)

    # ------------------------------------------------------------------
    # 7) Restore the original VST library size for each cell
    # ------------------------------------------------------------------
    imputed = imputed_norm * libsize[:, None]

    # ------------------------------------------------------------------
    # 8) OPTIONAL gene‑wise marginal scaling (off by default)
    # ------------------------------------------------------------------
    if gene_scaling:
        orig_gene_sum = X_arr.sum(axis=0)          # shape (n_genes,)
        imputed_gene_sum = imputed.sum(axis=0)

        # avoid division by zero – leave genes with zero imputed sum unchanged
        gene_scale = np.ones_like(orig_gene_sum, dtype=np.float64)
        mask = imputed_gene_sum > 0
        gene_scale[mask] = orig_gene_sum[mask] / imputed_gene_sum[mask]

        imputed = imputed * gene_scale  # broadcast over rows

    # ------------------------------------------------------------------
    # 9) Adaptive mixing with the raw counts (per‑gene)
    # ------------------------------------------------------------------
    if not (0.0 <= mix_alpha <= 1.0):
        raise ValueError("mix_alpha must be between 0 and 1")

    # Build a per‑gene mixing weight:
    #  * Genes with very low overall expression keep the raw counts (weight=1)
    #  * All other genes use the global `mix_alpha`.
    raw_gene_sum = X_arr.sum(axis=0)
    per_gene_mix = np.full(raw_gene_sum.shape, mix_alpha, dtype=np.float64)
    per_gene_mix[raw_gene_sum <= low_gene_cutoff] = 1.0  # pure raw for low‑expr

    # Broadcast the (1‑D) weight to the 2‑D matrix
    mix_factor = per_gene_mix[np.newaxis, :]          # shape (1, n_genes)
    imputed = imputed * (1.0 - mix_factor) + X_arr * mix_factor

    # ------------------------------------------------------------------
    # 10) Hard‑threshold to clean up tiny spurious values
    # ------------------------------------------------------------------
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 11) Final safety – non‑negative & proper dtype
    # ------------------------------------------------------------------
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
