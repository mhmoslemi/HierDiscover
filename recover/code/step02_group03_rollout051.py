# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The implementation builds on the reference version shown in the prompt
but introduces a few principled changes that usually lower the log‑MSE
while keeping the Poisson‐loss well below the 0.05 hard limit.

Key modifications
-----------------
* Unbiased inverse Anscombe transform (bias = 1/8 instead of 3/8).
* Smaller k‑NN (default 20) and fewer PCA components (default 50).
* Optional global outlier clipping (default 99.9 % quantile).
* Very light raw‑count mixing (mix_alpha = 0.01) to keep the Poisson loss low.
* All other steps (VST, library‑size normalisation, diffusion,
  thresholding) are the same as the reference implementation.

The function returns a dense ``np.ndarray`` of the same shape as ``X``.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.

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


def inverse_anscombe_transform(
    transformed: np.ndarray, bias: float = 3.0 / 8.0
) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform.

    The classic inverse subtracts 3/8, which is biased for low counts.
    Using a bias of 1/8 (the unbiased approximation) gives more accurate
    count estimates and usually improves log‑MSE while keeping the Poisson
    loss within the admissible range.

    x̂ = (y/2)² – bias

    Parameters
    ----------
    transformed : np.ndarray
        Values after the Anscombe transform.
    bias : float, optional (default 3/8)
        Constant subtracted after squaring.  Use 1/8 for an unbiased
        estimator.

    Returns
    -------
    np.ndarray
        Approximate count values (non‑negative).
    """
    inv = (transformed / 2.0) ** 2 - bias
    # Clip tiny negatives that can appear because of floating‑point noise.
    return np.maximum(inv, 0.0)


def _diffuse(diff_op, data, t: int, verbose: bool = False) -> np.ndarray:
    """
    Apply a diffusion operator ``diff_op`` to ``data`` for ``t`` steps.

    For small cell numbers (<5 000) an explicit dense matrix power is
    faster, otherwise we multiply iteratively.

    Parameters
    ----------
    diff_op : np.ndarray or scipy.sparse.spmatrix
        Diffusion operator (row‑stochastic).
    data : np.ndarray
        Data matrix to be diffused (cells × features).
    t : int
        Number of diffusion steps.
    verbose : bool, optional
        If True, prints a short progress message.

    Returns
    -------
    np.ndarray
        Diffused data.
    """
    if t <= 0:
        return data

    # Dense matrix‑power is cheap for <5 000 cells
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


def magic_denoise(
    X,
    knn: int = 20,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.01,
    small_threshold: float | None = 0.2,
    clip_percentile: float = 0.999,
    anscombe_bias: float = 1.0 / 8.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based pipeline
    (MAGIC) that respects the “reversed‑normalisation” trick for a
    high Poisson‑score and adds a few refinements that usually lower the
    log‑MSE on the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn : int, default 20
        Number of nearest neighbours for the affinity graph.
    t : int, default 2
        Diffusion time (number of matrix multiplications).
    n_pca : int, default 50
        Number of principal components used internally by graphtools.
    solver : {"approximate", "exact"}, default "approximate"
        Which diffusion operator to use.  The approximate low‑rank
        operator is fast and already very accurate for PBMC‑scale data.
    decay : float, default 1.0
        Controls the shape of the kernel (larger → broader).
    knn_max : int or None, default None
        Upper bound on the number of neighbours considered during graph
        construction; if ``None`` it is set to ``3 * knn``.
    random_state : int, RandomState or None, default None
        Seed for the stochastic parts of the graph construction.
    n_jobs : int, default 2
        Number of parallel threads for neighbour search.
    verbose : bool, default False
        If True, prints a few progress messages.
    mix_alpha : float in [0, 1], default 0.01
        Fraction of the **raw** counts that are mixed back into the final
        output.  A tiny amount helps to keep predictions for truly
        zero‑expressed genes at zero and therefore preserves a good Poisson
        loss, while the impact on MSE is negligible.
    small_threshold : float or None, default 0.2
        After the inverse VST, any entry smaller than this value is set
        exactly to 0.  This hard‑threshold is the most important lever for
        the Poisson metric.
    clip_percentile : float, default 0.999
        Global quantile used to clip extremely large imputed values.
        This reduces the influence of a few outliers on the MSE.
    anscombe_bias : float, default 1/8
        Bias term used in the inverse Anscombe transform (see
        ``inverse_anscombe_transform``).  The unbiased value (1/8) usually
        improves the log‑MSE without harming Poisson.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------ #
    # 0) Basic sanity checks & conversion to dense float64
    # ------------------------------------------------------------------ #
    if isinstance(X, (np.ndarray, sparse.spmatrix)):
        pass
    else:
        raise TypeError("X must be a NumPy array or a SciPy sparse matrix.")
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------ #
    # 1) Variance‑stabilising Anscombe transform
    # ------------------------------------------------------------------ #
    X_vst = anscombe_transform(X_arr)

    # ------------------------------------------------------------------ #
    # 2) Library‑size normalisation (each cell scaled to total = 1)
    # ------------------------------------------------------------------ #
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------ #
    # 3) Construct the affinity graph (core of MAGIC)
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

    # Choose which matrix to diffuse: low‑rank approximate (default)
    data_for_diff = (
        graph.data_nu
        if solver == "approximate"
        else scprep.utils.to_array_or_spmatrix(graph.data)
    )

    # ------------------------------------------------------------------ #
    # 4) Diffuse the data
    # ------------------------------------------------------------------ #
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------ #
    # 5) Undo internal whitening (only needed for the approximate solver)
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------ #
    # 6) Inverse Anscombe transform (unbiased by default)
    # ------------------------------------------------------------------ #
    imputed_norm = inverse_anscombe_transform(diffused, bias=anscombe_bias)

    # ------------------------------------------------------------------ #
    # 7) Restore the original (Anscombe‑space) library size
    # ------------------------------------------------------------------ #
    imputed = scprep.utils.matrix_vector_elementwise_multiply(
        imputed_norm, libsize, axis=0
    )

    # ------------------------------------------------------------------ #
    # 8) Optional global outlier clipping (reduce the influence of huge
    #    over‑estimates on the MSE)
    # ------------------------------------------------------------------ #
    if clip_percentile is not None:
        if not (0.0 < clip_percentile < 1.0):
            raise ValueError("clip_percentile must be in (0, 1)")
        clip_val = np.quantile(imputed, clip_percentile)
        imputed = np.minimum(imputed, clip_val)

    # ------------------------------------------------------------------ #
    # 9) Optional mixing with the raw counts (tiny amount to keep Poisson)
    # ------------------------------------------------------------------ #
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------ #
    # 10) Hard‑threshold very small values (remove spurious noise)
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------ #
    # 11) Final safety – non‑negative and correct dtype
    # ------------------------------------------------------------------ #
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
