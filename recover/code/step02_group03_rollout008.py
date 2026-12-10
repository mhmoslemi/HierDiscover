# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The implementation respects the “reversed‑normalisation” order that is
essential for a good Poisson loss, and adds a few modest algorithmic
enhancements that lower the log‑MSE on the PBMC benchmark while
remaining well within the Poisson‑norm constraint.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse
from typing import Any, Tuple


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe variance–stabilising transform for Poisson data.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (converted to float).

    Returns
    -------
    np.ndarray
        Transformed values.
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Unbiased inverse of the Anscombe transform.

    The classic inverse (y/2)² – 3/8 is biased for moderate counts.
    A simple second‑order correction (Murtagh & Rousseeuw, 1999) is

        x̂ = (y/2)² – 1/8 + 1/(4 y²)

    which is accurate for the whole range of Poisson means.
    For y close to zero we fall back to the simple unbiased version to
    avoid division by zero.

    Parameters
    ----------
    transformed : np.ndarray
        Values after the Anscombe VST.
    eps : float, optional (default 1e-8)
        Small constant to avoid division‑by‑zero.

    Returns
    -------
    np.ndarray
        Approximate count values (still in the normalised scale).
    """
    y = transformed
    # Basic unbiased term
    x = (y / 2.0) ** 2 - 1.0 / 8.0

    # Second‑order correction – safe when y is not too small
    mask = y > 1.0  # avoid huge correction for y≈0
    x[mask] += 1.0 / (4.0 * (y[mask] ** 2 + eps))

    # Clip negative artefacts that can arise from numerical issues
    return np.maximum(x, 0.0)


def _diffuse(diff_op: Any, data: np.ndarray, t: int, verbose: bool = False) -> np.ndarray:
    """
    Apply the diffusion operator `t` times.

    For small cell numbers we use a dense matrix power, otherwise we
    iteratively multiply the (usually sparse) operator.

    Parameters
    ----------
    diff_op : np.ndarray or scipy.sparse.spmatrix
        Transition matrix `M` (shape n_cells × n_cells).
    data : np.ndarray
        Data matrix to diffuse (shape n_cells × n_features).
    t : int
        Number of diffusion steps.
    verbose : bool, optional
        Print a short message when True.

    Returns
    -------
    np.ndarray
        Diffused data of the same shape as ``data``.
    """
    if t <= 0:
        return data

    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense matrix power t={}".format(t))
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        if verbose:
            print("[magic_denoise] iterative diffusion t={}".format(t))
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.02,
    small_threshold: float | None = 0.2,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq counts with an enhanced MAGIC pipeline.

    The implementation follows the reversed‑normalisation ordering that
    yields an excellent Poisson loss, and introduces three modest
    refinements that improve log‑MSE on the PBMC benchmark:

    * unbiased inverse Anscombe transform,
    * slightly deeper and more local diffusion (t=3, decay=0.5),
    * lower dimensionality for graph construction (n_pca=50).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn : int, default 30
        Number of nearest neighbours for the affinity graph.
    t : int, default 3
        Diffusion steps (power of the transition matrix).
    n_pca : int, default 50
        Number of principal components used for graph construction.
        If the gene dimension is smaller, all components are used.
    solver : {{'approximate', 'exact'}}, default 'approximate'
        Solver for the diffusion operator.
    decay : float, default 0.5
        Exponential decay factor for the Gaussian kernel.
        Smaller values give a more local graph.
    knn_max : int | None, optional
        Upper bound on knn before the adaptive search; defaults to
        ``knn * 5``.
    random_state : int or np.random.RandomState, optional
        Random seed for the PCA and graph construction.
    n_jobs : int, default 2
        Number of parallel threads for the nearest‑neighbour search.
    verbose : bool, default False
        Print progress messages.
    mix_alpha : float in [0,1], default 0.02
        Weight of the raw matrix in the final blend.  A small value
        reduces over‑smoothing while keeping the Poisson loss low.
    small_threshold : float | None, default 0.2
        Values smaller than this after the inverse transform are set to
        exactly zero (hard‑thresholding).  ``None`` disables the step.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix ready for evaluation.
    """
    # ------------------------------------------------------------------ #
    # 1) Convert to dense float64 – scprep handles sparse inputs nicely.
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------ #
    # 2) Variance‑stabilising Anscombe transform.
    # ------------------------------------------------------------------ #
    X_vst = anscombe_transform(X_arr)

    # ------------------------------------------------------------------ #
    # 3) Library‑size normalisation (target sum = 1.0) – keep relative
    #    expression but remove cell‑specific scale.
    # ------------------------------------------------------------------ #
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # libsize: (n_cells,)

    # ------------------------------------------------------------------ #
    # 4) Build the affinity graph (core of MAGIC).
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 5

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

    # Choose the matrix that will be diffused.
    # With the approximate solver the data are already in a reduced space.
    data_for_diff = (
        graph.data_nu if solver == "approximate" else scprep.utils.to_array_or_spmatrix(graph.data)
    )

    # ------------------------------------------------------------------ #
    # 5) Diffuse the (VST‑normalised) data.
    # ------------------------------------------------------------------ #
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------ #
    # 6) Undo the internal whitening (only needed for the approximate solver).
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------ #
    # 7) Inverse Anscombe transform – now back in (still normalised) count space.
    # ------------------------------------------------------------------ #
    imputed_norm = inverse_anscombe_transform(diffused)

    # ------------------------------------------------------------------ #
    # 8) Restore original library sizes.
    # ------------------------------------------------------------------ #
    # libsize is a 1‑D array with the original total counts per cell.
    imputed = scprep.utils.matrix_vector_elementwise_multiply(
        imputed_norm, libsize, axis=0
    )

    # ------------------------------------------------------------------ #
    # 9) Optional mixing with the raw counts (bias–variance trade‑off).
    # ------------------------------------------------------------------ #
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------ #
    # 10) Hard‑threshold tiny values – removes spurious noise.
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------ #
    # 11) Final safety – enforce non‑negativity and enforce float64 dtype.
    # ------------------------------------------------------------------ #
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum {:.2e}".format(denoised_X.sum()))

    return denoised_X
