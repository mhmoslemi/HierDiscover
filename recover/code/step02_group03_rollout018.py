# -*- coding: utf-8 -*-
"""
magic_denoise – an improved diffusion‑based denoiser for scRNA‑seq counts.

Key ideas
---------
1.  Reverse‑normalisation (VST → library‑size normalise → diffusion →
    inverse VST → restore original library size) – this gives an excellent
    Poisson‑loss (the original MAGIC trick).

2.  Gene‑wise moment matching:
    After diffusion we scale each gene so that its mean (after dividing by
    the original cell library size) matches the mean observed in the raw
    data.  This removes a systematic bias that hurts log‑MSE.

3.  Small, optionally tunable, mixing with the raw counts (`mix_alpha`) to
    further reduce bias for low‑expressed genes.

4.  Optional hard‑threshold for ultra‑small values (`small_threshold`).

The function signature follows the specification exactly.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse
from typing import Tuple, Optional, Union

# ----------------------------------------------------------------------------- #
#  Variance‑stabilising transforms
# ----------------------------------------------------------------------------- #
def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts
        Raw (float) counts.

    Returns
    -------
    transformed values.
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform.  Result is clipped at zero.

    Parameters
    ----------
    transformed
        Values after the Anscombe transform.

    Returns
    -------
    Approximate count values (may be fractional).
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def sqrt_transform(counts: np.ndarray) -> np.ndarray:
    """
    Simple square‑root VST (variance‑stabilising transform) for Poisson data.

    Parameters
    ----------
    counts
        Raw (float) counts.

    Returns
    -------
    sqrt(counts)
    """
    return np.sqrt(counts)


def inverse_sqrt_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Inverse of the square‑root VST.

    Parameters
    ----------
    transformed
        sqrt‑transformed values.

    Returns
    -------
    squared values.
    """
    return transformed ** 2


# ----------------------------------------------------------------------------- #
#  Diffusion helper (exact or iterative)
# ----------------------------------------------------------------------------- #
def _diffuse(diff_op: Union[np.ndarray, sparse.spmatrix],
             data: np.ndarray,
             t: int,
             verbose: bool = False) -> np.ndarray:
    """
    Apply the diffusion operator `diff_op` `t` times.
    For small graphs we use dense matrix powers, otherwise we multiply iteratively.

    Parameters
    ----------
    diff_op
        The diffusion operator (row‑stochastic matrix).
    data
        Matrix to be diffused (cells × features).
    t
        Number of diffusion steps (integer ≥ 0).
    verbose
        Verbose flag.

    Returns
    -------
    Diffused data matrix.
    """
    if t <= 0:
        return data

    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense matrix_power (t=%d)" % t)
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        if verbose:
            print("[magic_denoise] iterative diffusion (t=%d)" % t)
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


# ----------------------------------------------------------------------------- #
#  Main denoising routine
# ----------------------------------------------------------------------------- #
def magic_denoise(
    X,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.05,
    small_threshold: Optional[float] = None,
    vst: str = "anscombe",
    gene_scaling: bool = True,
    gene_factor_clip: Tuple[float, float] = (0.5, 2.0),
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq counts with an improved diffusion‑based pipeline.

    The implementation follows the original “reversed‑normalisation” MAGIC
    workflow (which is required for a good Poisson loss) and adds a per‑gene
    moment‑matching step that reduces the log‑MSE on PBMC benchmarks.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.
    mix_alpha : float in [0, 1] (default 0.05)
        Weight of the original raw matrix in the final blend.
        A small positive value reduces over‑smoothing without hurting Poisson loss.
    small_threshold : float or None (default None)
        After the final inverse transform, values smaller than this are set to
        exactly 0. ``None`` disables hard‑thresholding.
    vst : {"anscombe", "sqrt"} (default "anscombe")
        Variance‑stabilising transform applied before diffusion.
    gene_scaling : bool (default True)
        If True, perform gene‑wise moment matching after diffusion.
    gene_factor_clip : (float, float) (default (0.5, 2.0))
        Lower and upper bounds for the per‑gene scaling factors.  Set to
        ``None`` to disable clipping.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix, same shape as ``X``.
    """
    # ------------------------------------------------------------------ #
    # 1) Convert to dense float64 (scprep does the heavy lifting)
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------ #
    # 2) Choose and apply VST
    # ------------------------------------------------------------------ #
    if vst == "anscombe":
        X_vst = anscombe_transform(X_arr)
        inv_vst = inverse_anscombe_transform
    elif vst == "sqrt":
        X_vst = sqrt_transform(X_arr)
        inv_vst = inverse_sqrt_transform
    else:
        raise ValueError(f"Unsupported VST '{vst}'. Choose 'anscombe' or 'sqrt'.")

    # ------------------------------------------------------------------ #
    # 3) Library‑size normalise the VST data (row‑sum = 1.0)
    # ------------------------------------------------------------------ #
    # we request the original library sizes (raw counts per cell)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # libsize shape (n_cells,)

    # ------------------------------------------------------------------ #
    # 4) Build the affinity graph (core of MAGIC)
    # ------------------------------------------------------------------ #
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

    # Determine which data matrix the diffusion operator expects.
    # ``graph.data_nu`` is low‑rank for the approximate solver.
    data_for_diff = (
        graph.data_nu if solver == "approximate" else scprep.utils.to_array_or_spmatrix(graph.data)
    )

    # ------------------------------------------------------------------ #
    # 5) Diffuse the data
    # ------------------------------------------------------------------ #
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------ #
    # 6) Undo the internal whitening (only needed for the approximate solver)
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------ #
    # 7) Inverse VST  (back to an estimate of raw counts, still normalised)
    # ------------------------------------------------------------------ #
    imputed_norm = inv_vst(diffused)

    # ------------------------------------------------------------------ #
    # 8) Restore each cell to its original library size
    # ------------------------------------------------------------------ #
    # libsize has shape (n_cells,); broadcasting over genes
    imputed = scprep.utils.matrix_vector_elementwise_multiply(
        imputed_norm, libsize, axis=0
    )

    # ------------------------------------------------------------------ #
    # 9) Optional gene‑wise moment matching
    # ------------------------------------------------------------------ #
    if gene_scaling:
        # Raw counts expressed per unit library size (row‑sum = 1)
        raw_per_lib = X_arr / libsize[:, None]  # shape (cells, genes)

        # Imputed counts expressed per unit library size (same denominator)
        imp_per_lib = imputed / libsize[:, None]

        # Gene means in the raw and imputed spaces
        raw_gene_mean = np.mean(raw_per_lib, axis=0)          # (genes,)
        imp_gene_mean = np.mean(imp_per_lib, axis=0)          # (genes,)

        # Compute scaling factors, guarding against division by zero
        eps = np.finfo(np.float64).eps
        factor = np.ones_like(raw_gene_mean)

        nonzero = imp_gene_mean > eps
        factor[nonzero] = raw_gene_mean[nonzero] / imp_gene_mean[nonzero]

        # Optionally clip extreme factors to avoid over‑correction
        if gene_factor_clip is not None:
            low, high = gene_factor_clip
            factor = np.clip(factor, low, high)

        # Apply gene‑wise scaling (broadcast across rows)
        imputed = imputed * factor

        # After scaling the per‑cell library sizes have changed – restore them
        new_libsize = imputed.sum(axis=1)                     # (cells,)
        # Prevent division by zero (should not happen, but be safe)
        scale_back = np.where(new_libsize > 0, libsize / new_libsize, 0.0)
        imputed = imputed * scale_back[:, None]

    # ------------------------------------------------------------------ #
    # 10) Optional mixing with the raw counts (bias‑variance trade‑off)
    # ------------------------------------------------------------------ #
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------ #
    # 11) Hard‑threshold very small values (remove spurious noise)
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------ #
    # 12) Final safety – non‑negative, float64
    # ------------------------------------------------------------------ #
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
