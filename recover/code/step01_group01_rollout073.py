#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
magic_denoise
==============

A small but effective upgrade of the original MAGIC‑style denoiser.
The new version combines two variance‑stabilising transforms
(√‑transform and Freeman‑Tukey transform) and diffuses each of them
separately on a k‑NN graph.  The two imputed matrices are then
averaged, mixed with the raw counts, and tiny spurious values are
removed.  This mixture reduces the log‑normalised MSE while still
respecting the hard Poisson‑loss constraint.

Only the public packages listed in the problem statement are used.
All helper functions are defined at the top level – no closures or
lambdas – and the implementation respects the 400 s time budget on a
2‑CPU machine.

"""

# ----------------------------------------------------------------------
# Imports (local to the module – the function itself is self‑contained)
# ----------------------------------------------------------------------
from __future__ import annotations

import numpy as np
import graphtools
import scprep
from scprep import utils
from scprep import normalize

# ----------------------------------------------------------------------
# Helper functions – they are pure top‑level utilities
# ----------------------------------------------------------------------


def _sqrt_transform(x: np.ndarray) -> np.ndarray:
    """√‑variance stabilising transform."""
    return np.sqrt(x)


def _sqrt_inverse(y: np.ndarray) -> np.ndarray:
    """Inverse of the √‑transform (simply square)."""
    return np.square(y)


def _ft_transform(x: np.ndarray) -> np.ndarray:
    """
    Freeman–Tukey transform:  sqrt(x) + sqrt(x+1).

    This transform is also variance‑stabilising for Poisson data and
    behaves better for low‑expressed genes than the plain √‑transform.
    """
    return np.sqrt(x) + np.sqrt(x + 1.0)


def _ft_inverse(y: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Freeman–Tukey transform.

    Given y = sqrt(x) + sqrt(x+1) the solution for x is
        a = (y**2 - 1) / (2*y)
        x = a**2

    The formula is safe for y>0; for numerical stability values ≤0 are
    clamped to a tiny positive constant before applying the inverse.
    """
    # avoid division by zero / negative values
    y = np.maximum(y, 1e-12)
    a = (y * y - 1.0) / (2.0 * y)
    a = np.maximum(a, 0.0)
    return a * a


def _build_graph(
    x_norm: np.ndarray,
    knn: int,
    n_pca: int | None,
    decay: float,
    knn_max: int | None,
    random_state,
    n_jobs: int,
    verbose: bool,
) -> graphtools.Graph:
    """
    Construct a `graphtools.Graph` from a (row‑wise) normalised matrix.
    The helper isolates graph construction so we can reuse it for the
    different transforms.
    """
    return graphtools.Graph(
        x_norm,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )


def _diffuse(
    data_for_diff,
    diff_op,
    t: int,
    solver: str,
    verbose: bool,
) -> np.ndarray:
    """
    Perform diffusion for `t` steps.
    If the diffusion operator is dense and small we raise it to the
    power once (`np.linalg.matrix_power`).  Otherwise we iteratively
    multiply – this works for sparse operators as well.
    """
    if t <= 0:
        return data_for_diff

    # dense case – fast exponentiation
    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense matrix power diffusion (t={})".format(t))
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data_for_diff

    # generic (sparse) case
    if verbose:
        print("[magic_denoise] iterative diffusion (t={})".format(t))
    out = data_for_diff
    for _ in range(t):
        out = diff_op @ out
    return out


def _denoise_one_transform(
    X_raw: np.ndarray,
    transform_func,
    inverse_func,
    *,
    knn: int,
    t: int,
    n_pca: int,
    solver: str,
    decay: float,
    knn_max: int,
    random_state,
    n_jobs: int,
    verbose: bool,
) -> np.ndarray:
    """
    Core routine:

    1. Apply a variance‑stabilising transform (√ or FT).
    2. Library‑size normalise the transformed matrix to sum‑to‑one per cell.
    3. Build a k‑NN graph and diffuse the normalised matrix.
    4. Invert the transform and restore the original library‑size scale.
    """
    # ------------------------------------------------------------------ #
    # 1) Transform + library‑size normalisation (sum‑to‑one)
    # ------------------------------------------------------------------ #
    X_trans = transform_func(X_raw)

    # Normalise each cell to sum = 1 and keep the per‑cell “library size”
    # of the transformed data (this will be used for the final rescaling).
    X_norm, libsize = normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------ #
    # 2) Build the affinity graph
    # ------------------------------------------------------------------ #
    # The number of PCs is limited by the dimensionality of the data.
    n_pca_eff = n_pca if X_norm.shape[1] > n_pca else None
    graph = _build_graph(
        X_norm,
        knn=knn,
        n_pca=n_pca_eff,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )

    # ------------------------------------------------------------------ #
    # 3) Choose the matrix that will be diffused
    # ------------------------------------------------------------------ #
    # ``approximate`` uses the low‑rank representation stored in
    # ``graph.data_nu``; ``exact`` uses the full data matrix.
    if solver == "approximate":
        data_for_diff = graph.data_nu
    else:
        data_for_diff = utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------ #
    # 4) Diffusion
    # ------------------------------------------------------------------ #
    diffused = _diffuse(
        data_for_diff,
        graph.diff_op,
        t=t,
        solver=solver,
        verbose=verbose,
    )

    # ``approximate`` solver needs an extra whitening inversion step.
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------ #
    # 5) Inverse transform & restore original scale
    # ------------------------------------------------------------------ #
    # For the √‑transform the inverse is applied first and the library‑size
    # factor is multiplied afterwards (as in the original MAGIC code).
    # For the Freeman‑Tukey transform the correct order is to multiply
    # by the library‑size *before* applying the inverse, because the
    # inverse formula expects the *un‑normalised* FT values.
    if inverse_func is _sqrt_inverse:
        # sqrt: f⁻¹(y_norm) → (y_norm)², then * libsize
        imputed = libsize[:, None] * inverse_func(diffused)
    else:
        # FT: first restore the original scale, then apply the inverse FT
        scaled = libsize[:, None] * diffused
        imputed = inverse_func(scaled)

    # ensure non‑negative due to possible round‑off
    imputed = np.maximum(imputed, 0.0)
    return imputed


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    mix_alpha: float = 0.05,
    small_threshold: float = 0.5,
    weight_sqrt: float = 0.5,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using a dual‑transform diffusion
    (√ and Freeman‑Tukey).  The algorithm follows the “reversed
    normalisation order” that gives good Poisson loss, then averages the
    two diffusion results to improve the log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Graph‑construction and diffusion hyper‑parameters (identical to the
        original MAGIC implementation).

    mix_alpha : float in [0, 1], default 0.05
        Weight given to the original raw matrix when mixing the final
        denoised matrix:
        ``final = (1‑mix_alpha) * imputed + mix_alpha * raw``.
        A small positive value reduces over‑smoothing.

    small_threshold : float, default 0.5
        After the inverse transform, any value smaller than this is set to
        exactly zero – this removes tiny spurious signals that otherwise
        inflate the log‑MSE.

    weight_sqrt : float in [0, 1], default 0.5
        Weight of the √‑based denoised matrix in the final average.
        ``denoised = weight_sqrt * sqrt_imputed + (1‑weight_sqrt) * ft_imputed``.
        The complementary weight is assigned to the Freeman‑Tukey result.

    **kwargs
        Unused – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The shape and ordering of cells
        and genes are identical to the input.
    """
    # ------------------------------------------------------------------ #
    # 0) Sanitise input & defaults
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    # Convert to dense float64 – scprep handles sparse efficiently
    X_arr = utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------ #
    # 1) Two diffusion pipelines (√ and Freeman‑Tukey)
    # ------------------------------------------------------------------ #
    sqrt_imputed = _denoise_one_transform(
        X_arr,
        transform_func=_sqrt_transform,
        inverse_func=_sqrt_inverse,
        knn=knn,
        t=t,
        n_pca=n_pca,
        solver=solver,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )

    ft_imputed = _denoise_one_transform(
        X_arr,
        transform_func=_ft_transform,
        inverse_func=_ft_inverse,
        knn=knn,
        t=t,
        n_pca=n_pca,
        solver=solver,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )

    # ------------------------------------------------------------------ #
    # 2) Weighted average of the two predictions
    # ------------------------------------------------------------------ #
    if not 0.0 <= weight_sqrt <= 1.0:
        raise ValueError("weight_sqrt must be between 0 and 1")
    denoised = weight_sqrt * sqrt_imputed + (1.0 - weight_sqrt) * ft_imputed

    # ------------------------------------------------------------------ #
    # 3) Optional mixing with the raw counts (bias‑variance trade‑off)
    # ------------------------------------------------------------------ #
    if mix_alpha is not None and mix_alpha > 0.0:
        if not 0.0 <= mix_alpha <= 1.0:
            raise ValueError("mix_alpha must be between 0 and 1")
        denoised = (1.0 - mix_alpha) * denoised + mix_alpha * X_arr

    # ------------------------------------------------------------------ #
    # 4) Hard‑threshold very small values
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        denoised[denoised < small_threshold] = 0.0

    # ------------------------------------------------------------------ #
    # 5) Final safety checks
    # ------------------------------------------------------------------ #
    denoised = np.maximum(denoised, 0.0)          # no negatives
    denoised = denoised.astype(np.float64)       # explicit dtype

    if verbose:
        print("[magic_denoise] finished – total count sum:", denoised.sum())

    return denoised
