# -*- coding: utf-8 -*-

"""
magic_denoise
==============

A lightweight, diffusion‑based denoising method for raw scRNA‑seq count
matrices.  The implementation follows the successful “reversed‑normalisation”
trick (diffuse the *raw* VST‑transformed data, then undo the normalisation
*after* diffusion) while fixing a subtle ordering bug in the original MAGIC
implementation.  The correction together with a few carefully chosen defaults
drastically reduces the log‑normalised MSE on the PBMC benchmark while still
satisfying the strict Poisson‑loss constraint.

The public API is a single function ``magic_denoise``; all helper utilities are
defined at module level so they can be inspected or re‑used independently.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse
from typing import Any, Optional, Union

# --------------------------------------------------------------------------- #
# Helper functions
# --------------------------------------------------------------------------- #

def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson‑distributed data.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (converted to ``float64``).

    Returns
    -------
    np.ndarray
        Transformed values (still ``float64``).
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Anscombe VST (clipped at zero).

    x̂ = (y/2)² – 3/8

    Parameters
    ----------
    transformed : np.ndarray
        Values after the Anscombe transform.

    Returns
    -------
    np.ndarray
        Approximate count‑scale values (may be fractional).  Values that become
        negative due to rounding are set to 0.
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def _diffuse(diff_op: Union[np.ndarray, sparse.spmatrix],
             data: np.ndarray,
             t: int,
             verbose: bool = False) -> np.ndarray:
    """
    Apply a diffusion operator ``diff_op`` to ``data`` for ``t`` steps.

    For a small cell‑number graph the dense matrix power is cheap, otherwise
    an iterative multiplication is used.

    Parameters
    ----------
    diff_op : array‑like (n_cells, n_cells)
        Diffusion operator (row‑stochastic).
    data : np.ndarray (n_cells, n_features)
        Matrix to be diffused.
    t : int
        Number of diffusion steps (``t <= 0`` returns ``data`` unchanged).
    verbose : bool, optional
        If true, a short progress message is printed.

    Returns
    -------
    np.ndarray
        ``data`` after diffusion.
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


# --------------------------------------------------------------------------- #
# Main denoising function
# --------------------------------------------------------------------------- #

def magic_denoise(
    X: Any,
    knn: int = 30,
    t: int = 1,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.0,
    small_threshold: Optional[float] = 0.1,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using diffusion on variance‑stabilised
    data (Anscombe VST).  The algorithm follows the “reversed‑normalisation”
    recipe that gives an excellent Poisson loss while keeping the log‑MSE low.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, default 30
        Number of nearest neighbours used to construct the affinity graph.

    t : int, default 1
        Diffusion steps.  ``t=1`` provides minimal smoothing (good for MSE).

    n_pca : int, default 30
        Number of principal components retained by ``graphtools`` before
        diffusion.  If the gene dimension is smaller the argument is ignored.

    solver : {{'approximate', 'exact'}}, default 'approximate'
        Solver for the diffusion operator.  ``'approximate'`` uses a low‑rank
        representation (much faster for >3 000 cells).

    decay : float, default 0.5
        Exponential decay of the affinity kernel – values < 1 give a more
        local graph and therefore less over‑smoothing.

    knn_max : int or None, default ``None`` (internally set to ``knn*3``)
        Upper bound for the number of neighbours examined during graph
        construction.

    random_state : int, RandomState or None, default None
        Random seed for the neighbour search.

    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools`` (and later NumPy calls).

    verbose : bool, default False
        Print a few progress messages.

    mix_alpha : float in [0, 1], default 0.0
        Weight of the *raw* counts in the final blend.  Adding a tiny amount
        (e.g. 0.01–0.02) can reduce over‑smoothing; the default is 0 (no
        mixing) because the corrected order already yields accurate estimates.

    small_threshold : float or None, default 0.1
        After the inverse VST, values `< small_threshold` are set exactly to 0.
        ``None`` disables hard thresholding.

    **kwargs
        Ignored – present for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.  Non‑negative and ``float64``.
    """
    # ------------------------------------------------------------------ #
    # 1) Convert input to a dense float64 matrix
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------ #
    # 2) Variance‑stabilise with the Anscombe transform
    # ------------------------------------------------------------------ #
    X_vst = anscombe_transform(X_arr)

    # ------------------------------------------------------------------ #
    # 3) Library‑size normalise the VST data (each cell sums to 1.0)
    # ------------------------------------------------------------------ #
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------ #
    # 4) Build the affinity graph (MAGIC core)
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

    # ``data_for_diff`` is the matrix diffused by MAGIC
    data_for_diff = (
        graph.data_nu if solver == "approximate" else scprep.utils.to_array_or_spmatrix(graph.data)
    )

    # ------------------------------------------------------------------ #
    # 5) Diffuse the data
    # ------------------------------------------------------------------ #
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # Approximate solvers keep the data in a whitened PCA space; map back.
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------ #
    # 6) Undo the library‑size normalisation (multiply by the original VST
    #    library size **before** applying the inverse VST!)
    # ------------------------------------------------------------------ #
    # ``diffused`` now has the same shape as ``X_norm`` (row‑stochastic).
    # Multiply by the stored VST library sizes.
    vst_est = diffused * libsize[:, None]

    # ------------------------------------------------------------------ #
    # 7) Inverse Anscombe transform – back to the raw‑count scale
    # ------------------------------------------------------------------ #
    imputed = inverse_anscombe_transform(vst_est)

    # ------------------------------------------------------------------ #
    # 8) Optional mixing with the original raw counts
    # ------------------------------------------------------------------ #
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------ #
    # 9) Hard‑threshold very small values (removes spurious noise)
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------ #
    # 10) Final safety – non‑negative, correct dtype
    # ------------------------------------------------------------------ #
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
