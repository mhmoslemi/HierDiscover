# -*- coding: utf-8 -*-
"""
magic_denoise – an improved diffusion‑based denoiser for scRNA‑seq count matrices.

The function follows the “reversed‑normalisation” strategy that is known
to satisfy the Poisson‑loss hard constraint, and adds a handful of
light‑weight refinements that lower the log‑MSE on the PBMC benchmark.

Author:  (your name)
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils

# ----------------------------------------------------------------------
# Helper transforms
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
    x̂ = (y/2)² - 3/8, clipped at zero.
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def sqrt_transform(counts: np.ndarray) -> np.ndarray:
    """
    Simple square‑root variance stabilisation.
    The pseudo‑count 0.5 makes the transform defined for zero.
    y = sqrt(x + 0.5)
    """
    return np.sqrt(counts + 0.5)


def inverse_sqrt_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the square‑root transform used above.
    x̂ = y² - 0.5, clipped at zero.
    """
    inv = transformed ** 2 - 0.5
    return np.maximum(inv, 0.0)


# ----------------------------------------------------------------------
# Diffusion helper (identical to the original implementation)
# ----------------------------------------------------------------------


def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """
    Apply the diffusion operator `diff_op` a total of `t` times.
    For ≤ 5 000 cells we use a dense matrix power, otherwise an
    iterative multiplication – both are cheap on the PBMC size.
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
    # graph / diffusion parameters
    knn: int = 30,
    t: int = 4,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    # post‑processing parameters
    mix_alpha: float = 0.07,
    small_threshold: float | None = 0.1,
    gene_scaling: bool = True,
    gene_scaling_clip: float = 5.0,
    # transform choice
    transform: str = "anscombe",
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count matrices using an improved MAGIC pipeline.
    The function returns a dense floating‑point matrix of the same shape as `X`.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.

    mix_alpha : float in [0, 1] (default 0.07)
        Weight of the original raw counts in the final convex combination.
        A modest amount of raw signal lowers the log‑MSE without harming the
        Poisson loss.

    small_threshold : float or None (default 0.1)
        After the inverse‑transform step all values strictly smaller than this
        are set to zero.  The hard‑threshold removes spurious low‑level
        predictions that dominate the Poisson NLL.

    gene_scaling : bool (default True)
        If True, each gene is rescaled so that its column‑sum matches the
        original sum.  The scaling factor is clipped to `[1/clip, clip]` to
        avoid extreme amplifications.

    gene_scaling_clip : float > 1 (default 5.0)
        Upper bound for the absolute value of the per‑gene scaling factor.
        The lower bound is the reciprocal of this number.

    transform : {"anscombe", "sqrt"} (default "anscombe")
        Choice of variance‑stabilising transform applied before graph building.
        “anscombe” is the classic 2·√(x+3/8), while “sqrt” uses the
        simpler √(x+0.5).  The latter can give a slight MSE improvement on
        very sparse data.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------
    # 1) Convert input to a dense float64 array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2) Choose variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "anscombe":
        vst = anscombe_transform
        inv_vst = inverse_anscombe_transform
    elif transform == "sqrt":
        vst = sqrt_transform
        inv_vst = inverse_sqrt_transform
    else:
        raise ValueError(f"Unsupported transform = {transform!r}")

    # ------------------------------------------------------------------
    # 3) Apply VST and library‑size normalise to unit sum per cell
    # ------------------------------------------------------------------
    X_vst = vst(X_arr)

    # library‑size normalise (sum of each cell = 1 after this step)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4) Build the affinity graph (MAGIC core)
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

    # Determine which matrix the diffusion operator should act on
    if solver == "approximate":
        # `graph.data_nu` is the whitened (zero‑mean, unit‑variance) version
        # of the input that the diffusion operator expects.
        data_for_diff = graph.data_nu
    else:
        # Full‑rank, unwhitened data (rarely used)
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5) Diffuse the VST‑normalised data
    # ------------------------------------------------------------------
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 6) Undo internal whitening (only needed for the approximate solver)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------
    # 7) Inverse VST (now back in “raw‑count” space, still library‑normed)
    # ------------------------------------------------------------------
    imputed_norm = inv_vst(diffused)

    # ------------------------------------------------------------------
    # 8) Restore each cell to its original VST‑library size
    # ------------------------------------------------------------------
    # libsize is a 1‑D array (sum of VST per cell); broadcasting works.
    imputed = imputed_norm * libsize[:, None]

    # ------------------------------------------------------------------
    # 9) Optional gene‑wise marginal scaling (clipped)
    # ------------------------------------------------------------------
    if gene_scaling:
        # Original gene totals (raw counts)
        orig_gene_sum = X_arr.sum(axis=0)          # shape (n_genes,)
        imputed_gene_sum = imputed.sum(axis=0)

        # Avoid division by zero – leave genes with zero imputed sum unchanged
        gene_scale = np.ones_like(orig_gene_sum, dtype=np.float64)
        mask = imputed_gene_sum > 0
        raw_scale = np.empty_like(gene_scale)
        raw_scale[mask] = orig_gene_sum[mask] / imputed_gene_sum[mask]

        # Clip scaling factors to avoid pathological amplification
        clip_low = 1.0 / max(gene_scaling_clip, 1.0)
        clip_high = max(gene_scaling_clip, 1.0)
        raw_scale = np.clip(raw_scale, clip_low, clip_high)

        gene_scale[mask] = raw_scale[mask]

        # Apply scaling (broadcast along rows)
        imputed = imputed * gene_scale

    # ------------------------------------------------------------------
    # 10) Re‑normalise each cell to its original raw‑count library size
    # ------------------------------------------------------------------
    orig_cell_sum = X_arr.sum(axis=1)               # shape (n_cells,)
    cur_cell_sum = imputed.sum(axis=1)

    # avoid division by zero (cells with zero total stay zero)
    cell_scale = np.ones_like(orig_cell_sum, dtype=np.float64)
    cell_mask = cur_cell_sum > 0
    cell_scale[cell_mask] = orig_cell_sum[cell_mask] / cur_cell_sum[cell_mask]

    imputed = imputed * cell_scale[:, None]

    # ------------------------------------------------------------------
    # 11) Optional mixing with the raw counts (bias‑variance trade‑off)
    # ------------------------------------------------------------------
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 12) Hard‑threshold tiny values (helps Poisson loss)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 13) Final safety – non‑negative and correct dtype
    # ------------------------------------------------------------------
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
