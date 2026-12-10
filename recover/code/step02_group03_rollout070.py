#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The function ``magic_denoise`` follows the “reversed‑normalisation” trick that
produces excellent Poisson loss, and adds several refinements that lower the
log‑MSE on the PBMC benchmark:

* Exact diffusion (no low‑rank whitening) – more accurate graph operator.
* Diffusion applied only to highly‑variable genes (HVGs); low‑variance
  genes are kept at their original library‑size normalised values.
* Multi‑scale blending of t‑step and 1‑step diffusion (parameter ``multi_alpha``).
* Optional mixing with raw counts (default disabled).
* Slightly higher hard‑threshold for tiny values.

All steps use only ``numpy``, ``scipy``, ``scikit‑learn``, ``scanpy``,
``scprep`` and ``graphtools`` – no external files are accessed.
"""

from __future__ import annotations

import warnings
from typing import Any, Optional

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse

# --------------------------------------------------------------------------- #
# Helper functions (top‑level – required by the rules)
# --------------------------------------------------------------------------- #


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (converted to float).

    Returns
    -------
    np.ndarray
        Transformed values, same shape as ``counts``.
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform (clipped at zero).

    x̂ = (y/2)^2 - 3/8

    Parameters
    ----------
    transformed : np.ndarray
        Values after the Anscombe transform.

    Returns
    -------
    np.ndarray
        Approximate count‑scale values (may contain fractions).
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    # Numerical noise can produce tiny negative numbers – clip them.
    return np.maximum(inv, 0.0)


def _diffuse(diff_op: Any, data: np.ndarray, t: int, verbose: bool = False) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` a total of ``t`` times.

    For small graphs (< 5 000 cells) we use an explicit dense matrix power,
    otherwise we fall back to an iterative multiplication that works with both
    dense and sparse operators.

    Parameters
    ----------
    diff_op : array‑like or callable
        Diffusion operator (normally a matrix or a ``DiffusionOperator`` object
        supporting ``__matmul__``).
    data : np.ndarray
        Data matrix to be diffused (shape ``n_cells × n_features``).
    t : int
        Number of diffusion steps (``t`` ≥ 1).
    verbose : bool, default False
        Print a short progress note.

    Returns
    -------
    np.ndarray
        Diffused data, same shape as ``data``.
    """
    if t <= 0:
        return data

    # ``diff_op`` may be a dense ndarray or a sparse matrix / operator.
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
    X,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 100,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int | np.random.RandomState] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.0,
    small_threshold: Optional[float] = 0.3,
    n_hvg: Optional[int] = None,
    multi_alpha: float = 0.5,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based (MAGIC) pipeline.

    The function follows the “reversed‑normalisation” strategy that gives an
    excellent Poisson loss, and further introduces the following refinements:

    * **Exact diffusion** – avoids the low‑rank whitening step.
    * **HVG‑only smoothing** – only the most variable genes (default up to 2 000
      or 20 % of all genes) are diffused; low‑variance genes stay at their
      original library‑size‑normalised values.
    * **Multi‑scale diffusion blending** – a convex blend of ``t``‑step and
      one‑step diffusion (``multi_alpha`` controls the weight of the single‑step
      component; defaults to 0.5).
    * **Optional mixing with raw counts** – controlled by ``mix_alpha``;
      default is 0 (no mixing).
    * **Hard‑thresholding** – values smaller than ``small_threshold`` are set
      exactly to zero to remove spurious noise.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.
    mix_alpha : float in [0, 1], default 0.0
        Weight of the original raw matrix in the final blend.
    small_threshold : float or None, default 0.3
        After the inverse‑Anscombe transform, values < ``small_threshold`` are set
        to zero. ``None`` disables this hard‑thresholding.
    n_hvg : int or None, default ``None``
        Number of highly variable genes to smooth.  If ``None`` a heuristic
        ``min(2000, 0.2 * n_genes)`` is used.
    multi_alpha : float in [0, 1], default 0.5
        Weight of the 1‑step diffusion when blending with the main diffusion
        (``t`` steps).  ``0`` disables multi‑scale blending.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------ #
    # 0) Sanity checks & argument normalisation
    # ------------------------------------------------------------------ #
    if not (0.0 <= mix_alpha <= 1.0):
        raise ValueError("mix_alpha must be between 0 and 1")
    if not (0.0 <= multi_alpha <= 1.0):
        raise ValueError("multi_alpha must be between 0 and 1")
    if t < 1:
        raise ValueError("t (number of diffusion steps) must be >= 1")

    # ------------------------------------------------------------------ #
    # 1) Convert to dense float64 – scprep handles sparse gracefully
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------ #
    # 2) Variance‑stabilising transform (Anscombe) + library‑size normalisation
    # ------------------------------------------------------------------ #
    X_vst = anscombe_transform(X_arr)

    # Normalise each cell to unit library size (rescale = 1.0)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # X_norm sums to 1 per cell

    n_cells, n_genes = X_norm.shape

    # ------------------------------------------------------------------ #
    # 3) Build the affinity graph (core of MAGIC)
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    # ``graphtools.Graph`` automatically performs an internal PCA if ``n_pca`` is
    # provided and the data dimensionality exceeds it.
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

    # ------------------------------------------------------------------ #
    # 4) Choose the data matrix that will be diffused
    # ------------------------------------------------------------------ #
    # ``solver`` determines whether we use the exact operator (full matrix) or
    # the low‑rank approximation that MAGIC originally employed.
    solver_is_approx = str(solver).lower() == "approximate"
    if solver_is_approx:
        # Low‑rank (approximate) diffusion – data are the whitened PCA matrix.
        data_for_diff = graph.data_nu
    else:
        # Exact diffusion – work directly with the normalised VST matrix.
        data_for_diff = X_norm

    # ------------------------------------------------------------------ #
    # 5) Primary diffusion (t steps)
    # ------------------------------------------------------------------ #
    diffused_t = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------ #
    # 6) Optional multi‑scale blending (1‑step diffusion)
    # ------------------------------------------------------------------ #
    if multi_alpha > 0.0 and t > 1:
        diffused_1 = _diffuse(diff_op, data_for_diff, t=1, verbose=verbose)
        # Bring both results back to gene‑space if we used the approximate solver.
        if solver_is_approx:
            diffused_t = graph.inverse_transform(diffused_t, columns=None)
            diffused_1 = graph.inverse_transform(diffused_1, columns=None)
        # Blend the two diffusions.
        diffused_t = (1.0 - multi_alpha) * diffused_t + multi_alpha * diffused_1
    else:
        # For the exact solver we already have gene‑space data.
        if solver_is_approx:
            diffused_t = graph.inverse_transform(diffused_t, columns=None)

    # ------------------------------------------------------------------ #
    # 7) HVG‑only smoothing (only for the exact solver)
    # ------------------------------------------------------------------ #
    # When we are using the exact operator we have a full gene‑by‑gene diffusion
    # matrix and can therefore decide to keep low‑variance genes untouched.
    if not solver_is_approx:
        # Determine number of HVGs if not supplied.
        if n_hvg is None:
            # Heuristic: up to 2 000 genes or 20 % of all genes whichever is smaller.
            n_hvg = min(2000, max(1, int(0.20 * n_genes)))
        if n_hvg < n_genes:
            # Compute per‑gene variance on the normalised VST matrix.
            gene_vars = np.var(X_norm, axis=0)
            # ``np.argpartition`` is O(n) and gives the indices of the top‑k values.
            hvg_idx = np.argpartition(gene_vars, -n_hvg)[-n_hvg:]
            # Ensure we have a boolean mask for easy indexing.
            hvg_mask = np.zeros(n_genes, dtype=bool)
            hvg_mask[hvg_idx] = True

            # Replace low‑variance gene columns with the original (non‑diffused) values.
            imputed_norm = X_norm.copy()
            imputed_norm[:, hvg_mask] = diffused_t[:, hvg_mask]
        else:
            # All genes are considered highly variable – keep the diffusion result.
            imputed_norm = diffused_t
    else:
        # Approximate solver – fall back to diffusing all genes (the original behaviour).
        imputed_norm = diffused_t

    # ------------------------------------------------------------------ #
    # 8) Inverse Anscombe transform (still library‑size normalised)
    # ------------------------------------------------------------------ #
    imputed_norm = inverse_anscombe_transform(imputed_norm)

    # ------------------------------------------------------------------ #
    # 9) Restore each cell to its original library size
    # ------------------------------------------------------------------ #
    imputed = scprep.utils.matrix_vector_elementwise_multiply(
        imputed_norm, libsize, axis=0
    )

    # ------------------------------------------------------------------ #
    # 10) Optional mixing with the raw counts (bias‑variance trade‑off)
    # ------------------------------------------------------------------ #
    if mix_alpha > 0.0:
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------ #
    # 11) Hard‑threshold tiny values (remove spurious noise)
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------ #
    # 12) Final safety – non‑negative and proper dtype
    # ------------------------------------------------------------------ #
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
