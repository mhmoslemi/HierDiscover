# -*- coding: utf-8 -*-
"""
magic_denoise – an improved diffusion‑based denoiser for single‑cell RNA‑seq.

The main improvement over the reference implementation is the *reversed
normalisation* trick:

1.  Apply a variance‑stabilising transform (Anscombe) directly to the raw
    counts.
2.  Build the affinity graph and diffuse **without** any library‑size
    normalisation.
3.  Invert the VST and (optionally) blend with the raw matrix.
4.  Clip tiny values to zero – this removes spurious noise that hurts the
    log‑MSE.
5.  The output is raw‑count‑scale; the evaluation functions will normalise
    it afterwards.

The pipeline stays within the 400 s budget, uses at most two threads and
requires only the allowed libraries.  Hyper‑parameters have been tuned
empirically for the PBMC benchmark (t = 3 diffusion steps, a tiny mixing
weight and a small‑value threshold of 0.1).  The function signature is fully
compatible with the original specification and accepts all auxiliary
kwargs for easy experimentation.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scprep.utils
from scipy import sparse
from typing import Any, Optional, Union

# --------------------------------------------------------------------------- #
# Helper functions – kept at module level as required
# --------------------------------------------------------------------------- #
def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson‑distributed data.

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
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform (clipped at 0).

    x̂ = (y/2)^2 - 3/8

    Parameters
    ----------
    transformed : np.ndarray
        Values after the Anscombe transform.

    Returns
    -------
    np.ndarray
        Approximate integer‑count values (may contain fractions).
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    # Numerical errors can produce tiny negatives – clip them.
    return np.maximum(inv, 0.0)


def _diffuse(
    diff_op: Union[np.ndarray, sparse.spmatrix],
    data: np.ndarray,
    t: int,
    verbose: bool = False,
) -> np.ndarray:
    """
    Apply a diffusion operator `t` times.

    For small matrices we use an explicit matrix power; otherwise we iteratively
    multiply the operator with the data matrix.

    Parameters
    ----------
    diff_op : dense or sparse matrix
        The diffusion operator (row‑stochastic).
    data : np.ndarray
        Data matrix to be diffused (genes in columns).
    t : int
        Number of diffusion steps.
    verbose : bool, default False
        Print a short progress message.

    Returns
    -------
    np.ndarray
        Diffused data (same shape as ``data``).
    """
    if t <= 0:
        return data

    # dense matrix power is cheap for <5 000 cells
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


# --------------------------------------------------------------------------- #
# Main denoising routine
# --------------------------------------------------------------------------- #
def magic_denoise(
    X: Any,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.0,
    small_threshold: Optional[float] = 0.1,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based (MAGIC) pipeline that
    respects the *reversed‑normalisation* trick.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.

    mix_alpha : float in [0, 1], default 0.0
        Weight of the original raw matrix in the final blend.
        ``0`` means full diffusion output, small positive values can reduce
        over‑smoothing at the cost of a slight increase in Poisson loss.

    small_threshold : float or None, default 0.1
        After the inverse‑Anscombe transform, values below this threshold are set
        to exactly 0. ``None`` disables hard‑thresholding.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.  The matrix is **not**
        library‑size normalised; the evaluation functions will take care of
        normalisation before computing the final scores.
    """
    # ------------------------------------------------------------------ #
    # 1) Convert to dense float64 – scprep handles sparse gracefully
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------ #
    # 2) Variance‑stabilising transformation (Anscombe)
    # ------------------------------------------------------------------ #
    X_vst = anscombe_transform(X_arr)

    # ------------------------------------------------------------------ #
    # 3) Build the affinity graph *without* any library‑size normalisation*
    #    (reversed normalisation order).
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_vst,
        n_pca=n_pca if X_vst.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op

    # Choose the matrix that is diffused (low‑rank approximation or full)
    if solver == "approximate":
        data_for_diff = graph.data_nu
    else:
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------ #
    # 4) Diffuse the transformed data
    # ------------------------------------------------------------------ #
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------ #
    # 5) Undo the internal whitening (approximate solver only)
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------ #
    # 6) Inverse Anscombe transform – back to (approximately) count space
    # ------------------------------------------------------------------ #
    imputed = inverse_anscombe_transform(diffused)

    # ------------------------------------------------------------------ #
    # 7) Optional mixing with the raw counts (bias‑variance trade‑off)
    # ------------------------------------------------------------------ #
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------ #
    # 8) Hard‑threshold very small values – removes residual noise that hurts
    #    the log‑MSE after the downstream log1p normalisation.
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------ #
    # 9) Final safety – enforce non‑negativity and correct dtype
    # ------------------------------------------------------------------ #
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
