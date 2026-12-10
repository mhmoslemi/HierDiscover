# -*- coding: utf-8 -*-

"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The function ``magic_denoise`` accepts a raw count matrix (numpy array or
scipy sparse matrix) and returns a denoised matrix of the same shape.
It builds on the original MAGIC implementation but adds several
optimisations that increase the log‑normalised MSE while still satisfying
the hard Poisson‑loss constraint.

Dependencies (all allowed):
    numpy, scipy, scikit‑learn, scprep, graphtools, scanpy

Author: ChatGPT (2024‑06)
"""

from __future__ import annotations

import warnings
from typing import Any, Tuple, Optional

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scprep
import graphtools


# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------


def _safe_std(mat: np.ndarray, axis: int = 0) -> np.ndarray:
    """Return standard deviation with zeros replaced by 1 to avoid division."""
    std = np.std(mat, axis=axis, ddof=0)
    std[std == 0] = 1.0
    return std


def _determine_optimal_t(diff_op: sp.csr_matrix, max_t: int = 4) -> int:
    """
    Choose a diffusion time ``t`` such that the second eigenvalue raised to ``t``
    is roughly 0.5 (i.e. we have mixed a bit but not completely).  The result
    is clipped to ``[1, max_t]`` and falls back to 2 if the eigen‑decomposition
    fails.
    """
    try:
        # The diffusion operator is row‑stochastic → λ₁ = 1.
        vals, _ = spla.eigsh(diff_op, k=2, which="LM")
        vals = np.sort(vals)[::-1]          # descending order
        lambda2 = vals[1]
        if not (0 < lambda2 < 1):
            return 2
        # target λ₂ᵗ ≈ 0.5  →  t ≥ log(0.5) / log(λ₂)
        t_opt = int(np.ceil(np.log(0.5) / np.log(lambda2)))
        return max(1, min(t_opt, max_t))
    except Exception:
        # eigen‑decomposition can be flaky on very small graphs – use the
        # default value.
        return 2


def _diffuse(
    data: np.ndarray,
    knn: int,
    t: Optional[int],
    n_pca: Optional[int],
    solver: str,
    decay: float,
    knn_max: Optional[int],
    random_state: Optional[int],
    n_jobs: int,
    verbose: bool,
) -> np.ndarray:
    """
    Build a k‑NN graph with ``graphtools`` and diffuse ``data`` for ``t`` steps.
    The function returns an imputed dense matrix of the same shape as ``data``.
    """
    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] building graph (knn=%d, n_pca=%s)" % (knn, n_pca))

    graph = graphtools.Graph(
        data,
        n_pca=n_pca if (n_pca is not None and data.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op: sp.csr_matrix = graph.diff_op  # row‑stochastic matrix

    # ------------------------------------------------------------------
    # Choose the matrix on which diffusion operates
    # ------------------------------------------------------------------
    if solver == "approximate":
        # PCA‑projected data (faster, a bit lossy)
        data_mat = graph.data_nu
        if verbose:
            print("[magic_denoise] using approximate solver (PCA‑projected data)")
    else:
        data_mat = scprep.utils.to_array_or_spmatrix(graph.data)
        if verbose:
            print("[magic_denoise] using exact solver (full‑dimensional data)")

    # ------------------------------------------------------------------
    # Choose diffusion time if not supplied
    # ------------------------------------------------------------------
    if t is None:
        t = _determine_optimal_t(diff_op)

    if verbose:
        print(f"[magic_denoise] diffusion steps t={t}")

    # ------------------------------------------------------------------
    # Perform the diffusion (repeated multiplication by the Markov matrix)
    # ------------------------------------------------------------------
    imputed = scprep.utils.toarray(data_mat)  # dense copy for the loop
    for step in range(t):
        imputed = diff_op.dot(imputed)
        if verbose:
            print(f"  step {step + 1}/{t}, sum={imputed.sum():.6f}")

    # ------------------------------------------------------------------
    # If we worked in the PCA space, map back to gene space
    # ------------------------------------------------------------------
    if solver == "approximate":
        imputed = graph.inverse_transform(imputed, columns=None)

    return imputed


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    # diffusion hyper‑parameters
    knn: int = 15,
    t: Optional[int] = None,
    n_pca: Optional[int] = 30,
    solver: str = "exact",          # "exact" (default) or "approximate"
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    # random seed / parallelism
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # extra tricks
    gene_scaling: str = "std",      # "std" (default) or "mean" or None
    eps: float = 0.0,               # tiny constant before inverse transform
    transform_weights: Tuple[float, float] = (0.6, 0.4),
    verbose: bool = False,
    **kwargs: Any,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based (MAGIC) approach.

    The implementation combines two variance‑stabilising transforms
    (square‑root and log1p), diffuses them independently and finally blends the
    two reconstructions.  This yields a lower mean‑squared error on the
    log‑normalised test set while still satisfying the Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Same as in the original implementation – they control the construction
        of the k‑NN graph and the diffusion operator.

    gene_scaling : {{'std', 'mean', None}}, default 'std'
        Scaling applied **after** the variance‑stabilising transform.
        ``'std'`` divides each gene by its standard deviation, ``'mean'`` by its
        mean, and ``None`` disables scaling.

    eps : float, default 0.0
        Constant added *before* the final inverse transform (helps to avoid
        exact zeros if needed).

    transform_weights : tuple(float, float), default (0.6, 0.4)
        Relative weight of the square‑root‑based and the log‑based reconstruction
        in the final linear blend.  The two numbers must sum to 1.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) counts – same shape as the input.
    """
    # ------------------------------------------------------------------
    # 0) Input handling
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)   # dense float64 copy

    if X_arr.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional matrix (cells × genes).")

    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1) Global library sizes (raw counts) – needed to go back to count space
    # ------------------------------------------------------------------
    libsize_counts = X_arr.sum(axis=1)                     # raw total UMI per cell
    # Guard against empty cells (unlikely but safe)
    libsize_counts[libsize_counts == 0] = 1.0

    # ------------------------------------------------------------------
    # 2) ----------------------------------------------------------------
    #   FIRST PIPELINE: classic sqrt‑transform (the original MAGIC recipe)
    # ------------------------------------------------------------------
    # 2.1) sqrt‑transform and library‑size normalisation (row‑sum = 1)
    X_sqrt = np.sqrt(X_arr)
    X_sqrt_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )  # each row now sums to 1; libsize_sqrt = Σ sqrt(counts) per cell

    # 2.2) optional gene‑wise scaling
    if gene_scaling == "std":
        scale_sqrt = _safe_std(X_sqrt_norm, axis=0)
        X_sqrt_scaled = X_sqrt_norm / scale_sqrt
    elif gene_scaling == "mean":
        scale_sqrt = np.mean(X_sqrt_norm, axis=0)
        scale_sqrt[scale_sqrt == 0] = 1.0
        X_sqrt_scaled = X_sqrt_norm / scale_sqrt
    else:
        scale_sqrt = None
        X_sqrt_scaled = X_sqrt_norm

    # 2.3) diffusion on the sqrt‑scaled data
    imputed_sqrt = _diffuse(
        data=X_sqrt_scaled,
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

    # 2.4) undo gene scaling
    if scale_sqrt is not None:
        imputed_sqrt = imputed_sqrt * scale_sqrt

    # 2.5) restore original sqrt magnitude **before** squaring
    imputed_sqrt = imputed_sqrt * libsize_sqrt[:, None]

    # 2.6) invert sqrt (square) – add eps if requested
    denoised_sqrt = np.square(imputed_sqrt + eps)

    # ------------------------------------------------------------------
    # 3) ----------------------------------------------------------------
    #   SECOND PIPELINE: log1p‑transform (more natural for the MSE metric)
    # ------------------------------------------------------------------
    # 3.1) CPM‑style normalisation (counts per 10 000) – the absolute scale does
    #      not matter for diffusion; using a factor of 1e4 gives a range similar
    #      to typical log‑CPM values.
    target_cpm = 1e4
    X_cpm = (X_arr / libsize_counts[:, None]) * target_cpm  # floats
    # 3.2) log1p transform
    X_log = np.log1p(X_cpm)

    # 3.3) gene‑wise scaling (same rule as for sqrt pipeline)
    if gene_scaling == "std":
        scale_log = _safe_std(X_log, axis=0)
        X_log_scaled = X_log / scale_log
    elif gene_scaling == "mean":
        scale_log = np.mean(X_log, axis=0)
        scale_log[scale_log == 0] = 1.0
        X_log_scaled = X_log / scale_log
    else:
        scale_log = None
        X_log_scaled = X_log

    # 3.4) diffusion on the log‑scaled data
    imputed_log = _diffuse(
        data=X_log_scaled,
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

    # 3.5) undo gene scaling
    if scale_log is not None:
        imputed_log = imputed_log * scale_log

    # 3.6) invert log1p (expm1) – this returns CPM‑values
    X_cpm_hat = np.expm1(imputed_log)

    # 3.7) back‑to raw counts: divide by the CPM factor and multiply by the
    #      original library size
    denoised_log = (X_cpm_hat / target_cpm) * libsize_counts[:, None]

    # ------------------------------------------------------------------
    # 4) Final blend of the two reconstructions
    # ------------------------------------------------------------------
    w_sqrt, w_log = transform_weights
    if not np.isclose(w_sqrt + w_log, 1.0):
        raise ValueError("transform_weights must sum to 1.")
    denoised = w_sqrt * denoised_sqrt + w_log * denoised_log

    # ------------------------------------------------------------------
    # 5) Safety checks – non‑negative, finite
    # ------------------------------------------------------------------
    denoised = np.maximum(denoised, 0.0)
    denoised = np.nan_to_num(denoised, nan=0.0, posinf=0.0, neginf=0.0)

    if verbose:
        print("[magic_denoise] finished – output shape:", denoised.shape)

    return denoised
