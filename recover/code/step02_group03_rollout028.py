# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq counts.

The implementation follows the “reversed‑normalisation” trick that gives an
excellent Poisson loss, but diffuses the data in log‑space (the space in which
the MSE is evaluated) and restores each cell to its original library size.
All parameters are compatible with the original implementation.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.normalize
import scprep.utils

# --------------------------------------------------------------------------- #
# Helper transforms (VST & its inverse) – kept for backward compatibility.
# --------------------------------------------------------------------------- #
def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform.
    x̂ = (y/2)^2 - 3/8  (clipped at zero).
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


# --------------------------------------------------------------------------- #
# Diffusion helper – works for dense or sparse diffusion operators.
# --------------------------------------------------------------------------- #
def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """
    Apply a diffusion operator `t` times.
    For small graphs we raise the matrix to a power, otherwise we multiply
    iteratively (the latter works with sparse matrices).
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


# --------------------------------------------------------------------------- #
# Main denoising routine
# --------------------------------------------------------------------------- #
def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.01,
    small_threshold: float | None = None,
    transform: str = "log",
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.

    mix_alpha : float in [0, 1], default 0.01
        Weight of the raw matrix in the final blend.
        A tiny positive value reduces over‑smoothing without hurting Poisson loss.

    small_threshold : float or None, default None
        If not ``None``, values < ``small_threshold`` are set to exactly 0 after
        the inverse transform.  This can be used to force hard sparsity.

    transform : {"log", "anscombe"}, default "log"
        Which variance‑stabilising transform to apply before diffusion.
        ``log`` works in the same space as the MSE evaluation and typically
        yields a lower log‑MSE; ``anscombe`` reproduces the original MAGIC
        behaviour.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------- #
    # 1) Convert to dense float64 (scprep handles sparse gracefully)
    # ------------------------------------------------------------------- #
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # Guard against empty rows (cells with zero total counts)
    libsize = X_arr.sum(axis=1)
    zero_lib = libsize == 0
    if np.any(zero_lib):
        # replace zero library sizes with 1 to avoid divide‑by‑zero;
        # those rows will stay all‑zeros throughout the pipeline.
        libsize[zero_lib] = 1.0

    # ------------------------------------------------------------------- #
    # 2) Library‑size normalisation to unit sum per cell (total = 1)
    # ------------------------------------------------------------------- #
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_arr, target_sum=1.0, return_library_size=False
    )  # shape (n_cells, n_genes), each row sums to 1

    # ------------------------------------------------------------------- #
    # 3) Choose and apply a variance‑stabilising transform
    # ------------------------------------------------------------------- #
    if transform == "anscombe":
        # Classic VST used by the original MAGIC implementation
        X_vst = anscombe_transform(X_norm * libsize[:, None])  # back‑to raw scale
        X_vst, _ = scprep.normalize.library_size_normalize(
            X_vst, target_sum=1.0, return_library_size=False
        )
        # No further standardisation – diffusion works on the normalised VST data
        data_for_graph = X_vst
        inverse_transform = inverse_anscombe_transform
    elif transform == "log":
        # Log‑space diffusion – aligns with the MSE evaluation (log1p after normalisation)
        X_log = np.log1p(X_norm)               # log1p of proportions (row sum = 1)
        # Gene‑wise standardisation (zero mean, unit variance)
        gene_mean = X_log.mean(axis=0, keepdims=True)
        gene_std = X_log.std(axis=0, keepdims=True)
        gene_std[gene_std == 0] = 1.0          # protect against constant genes
        X_std = (X_log - gene_mean) / gene_std
        data_for_graph = X_std
        # Functions to undo the two steps (standardisation → log → proportion)
        def inverse_transform(diffused: np.ndarray) -> np.ndarray:
            # Undo standardisation
            unstd = diffused * gene_std + gene_mean
            # Inverse of log1p
            prop = np.expm1(unstd)
            # Numerical issues can produce tiny negatives – clip them
            return np.maximum(prop, 0.0)
    else:
        raise ValueError("transform must be either 'log' or 'anscombe'")

    # ------------------------------------------------------------------- #
    # 4) Build the affinity graph (core of MAGIC)
    # ------------------------------------------------------------------- #
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        data_for_graph,
        n_pca=n_pca if data_for_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
        # The Graph class internally centres & scales internally; we already
        # performed our own gene‑wise standardisation, so we keep `preprocess`
        # at its default (None) to avoid double‑scaling.
    )

    # ------------------------------------------------------------------- #
    # 5) Diffuse the data
    # ------------------------------------------------------------------- #
    diff_op = graph.diff_op

    # What matrix should be diffused?  With the “approximate” solver we have a
    # low‑rank representation (`graph.data_nu`); otherwise we diffuse the full
    # (possibly dense) matrix.
    if solver == "approximate":
        data_to_diffuse = graph.data_nu
    else:
        data_to_diffuse = scprep.utils.to_array_or_spmatrix(graph.data)

    diffused = _diffuse(diff_op, data_to_diffuse, t=t, verbose=verbose)

    # If the approximate solver was used we must map the low‑rank result back
    # to the original gene space.
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------- #
    # 6) Inverse the transform (log‑space → proportions or VST → counts)
    # ------------------------------------------------------------------- #
    imputed_norm = inverse_transform(diffused)

    # ------------------------------------------------------------------- #
    # 7) Re‑scale each cell to its original library size.
    #    This guarantees that the total count per cell equals the observed total.
    # ------------------------------------------------------------------- #
    # Compute per‑cell sums after the inverse transform (may deviate from 1)
    row_sums = imputed_norm.sum(axis=1, keepdims=True)
    # Avoid division by zero – cells that were all‑zero stay zero
    row_sums[row_sums == 0] = 1.0
    scaling = libsize[:, None] / row_sums
    imputed_raw = imputed_norm * scaling

    # ------------------------------------------------------------------- #
    # 8) Optional mixing with the raw counts (bias–variance trade‑off)
    # ------------------------------------------------------------------- #
    if mix_alpha is not None and mix_alpha != 0.0:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed_raw = (1.0 - mix_alpha) * imputed_raw + mix_alpha * X_arr

    # ------------------------------------------------------------------- #
    # 9) Hard‑threshold very small values (optional sparsity)
    # ------------------------------------------------------------------- #
    if small_threshold is not None:
        imputed_raw[imputed_raw < small_threshold] = 0.0

    # ------------------------------------------------------------------- #
    # 10) Final safety – non‑negative, correct dtype, and restore zero‑lib rows
    # ------------------------------------------------------------------- #
    denoised_X = np.maximum(imputed_raw, 0.0).astype(np.float64)

    # Cells that originally had zero library size should stay zero after
    # denoising (they contain no biological information).
    if np.any(zero_lib):
        denoised_X[zero_lib, :] = 0.0

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
