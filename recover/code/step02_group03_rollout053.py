# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The routine follows the proven “reversed‑normalisation” pipeline
(Anscombe VST → library‑size normalisation → graph diffusion → inverse VST
→ restore library sizes) and adds a few refinements that lower the
log‑MSE while still satisfying the Poisson‑norm > 0.97 constraint.

Author:  Your Name
Date:    2026‑12‑10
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
        Raw (float) count matrix.

    Returns
    -------
    np.ndarray
        Transformed matrix.
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform (with clipping at zero).

    x̂ = (y/2)² – 3/8

    Parameters
    ----------
    transformed : np.ndarray
        Matrix after the Anscombe transform.

    Returns
    -------
    np.ndarray
        Approximate counts (still float, non‑negative).
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """
    Apply a graph diffusion operator ``t`` times.

    For small graphs (≤ 5 000 cells) a dense matrix power is used,
    otherwise an iterative multiplication is performed.

    Parameters
    ----------
    diff_op : array‑like (n_cells × n_cells)
        Right‑stochastic diffusion operator.
    data : array‑like (n_cells × n_features)
        Data to be diffused.
    t : int
        Number of diffusion steps (must be ≥ 0).
    verbose : bool, default False
        Print short progress messages.

    Returns
    -------
    np.ndarray
        Diffused data.
    """
    if t <= 0:
        return data

    # dense matrix‑power is cheap for <5 000 cells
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
    knn: int = 30,
    t: int = 2,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.05,
    small_threshold: float | None = None,
    blend: bool = True,
    blend_weight: float = 0.5,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an enhanced MAGIC pipeline.

    The implementation keeps the “reversed‑normalisation” trick that gives
    an excellent Poisson loss, and adds:
      * optional blending of the 1‑step and the ``t``‑step diffusion,
      * a slightly larger mixing weight with the raw matrix,
      * removal of the hard‑threshold on tiny values (``small_threshold=None``).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        See the original MAGIC implementation.

    mix_alpha : float in [0, 1], default 0.05
        Weight of the original raw matrix in the final blend.
        A modest positive value reduces over‑smoothing without hurting the
        Poisson constraint.

    small_threshold : float or None, default None
        If not ``None``, values smaller than this are forced to zero.
        Setting it to ``None`` (default) retains tiny positive values,
        which improves the log‑MSE.

    blend : bool, default True
        When ``True`` a weighted combination of the 1‑step and the ``t``‑step
        diffusion is used (see ``blend_weight``).

    blend_weight : float in [0, 1], default 0.5
        Relative weight of the 1‑step diffusion when ``blend=True``.
        ``blend_weight=0.5`` gives an equal contribution of the two
        diffusion depths.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # --------------------------------------------------------------- #
    # 1. Convert to dense float64 – scprep handles sparse gracefully
    # --------------------------------------------------------------- #
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # --------------------------------------------------------------- #
    # 2. Variance‑stabilising Anscombe transform + library‑size normalise
    # --------------------------------------------------------------- #
    X_vst = anscombe_transform(X_arr)

    # Normalise each cell to a total of 1.0 (later we restore the original
    # library size).  Return the library‑size vector for the back‑scaling step.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------- #
    # 3. Construct the affinity graph (core of MAGIC)
    # --------------------------------------------------------------- #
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

    # Choose the matrix that is actually diffused.
    # ``approximate`` uses the internally whitened data (faster);
    # the exact solver works on the original centred matrix.
    if solver == "approximate":
        data_for_diff = graph.data_nu
    else:
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------- #
    # 4. Diffuse the data
    # --------------------------------------------------------------- #
    if blend:
        # 1‑step diffusion
        diffused_1 = diff_op @ data_for_diff

        # Full‑t diffusion (default t≥1)
        diffused_T = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

        # Blend the two diffusion depths
        bw = float(blend_weight)
        if not (0.0 <= bw <= 1.0):
            raise ValueError("blend_weight must be between 0 and 1")
        diffused = bw * diffused_1 + (1.0 - bw) * diffused_T
    else:
        diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # --------------------------------------------------------------- #
    # 5. Undo the internal whitening (only needed for the approx. solver)
    # --------------------------------------------------------------- #
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # --------------------------------------------------------------- #
    # 6. Inverse Anscombe transform  (back to (normalised) count space)
    # --------------------------------------------------------------- #
    imputed_norm = inverse_anscombe_transform(diffused)

    # --------------------------------------------------------------- #
    # 7. Restore original library sizes (cell‑wise scaling)
    # --------------------------------------------------------------- #
    imputed = scprep.utils.matrix_vector_elementwise_multiply(
        imputed_norm, libsize, axis=0
    )

    # --------------------------------------------------------------- #
    # 8. Optional mixing with the raw counts (bias‑variance trade‑off)
    # --------------------------------------------------------------- #
    if mix_alpha is not None and mix_alpha != 0.0:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # --------------------------------------------------------------- #
    # 9. Hard‑threshold very small values (user‑controlled)
    # --------------------------------------------------------------- #
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # --------------------------------------------------------------- #
    # 10. Final safety – enforce non‑negativity and correct dtype
    # --------------------------------------------------------------- #
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
