#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The function `magic_denoise` implements:
  1.  Freeman‑Tukey (FT) variance‑stabilising transform.
  2.  Library‑size normalisation (row‑sums = 1) on the FT‑transformed matrix.
  3.  Optional gene‑wise scaling to unit mean.
  4.  Construction of a k‑NN affinity graph (graphtools) and diffusion
      (t diffusion steps).
  5.  Inverse gene‑scaling and inverse FT transform.
  6.  Linear blending of the imputed FT matrix with the original FT matrix
      (`alpha` controls the weight of the imputed signal).
  7.  Re‑scaling each cell to its original total UMI count.

The returned array has the same shape as the input count matrix and can be
directly fed to the provided evaluation functions.
"""

from __future__ import annotations

import warnings
from typing import Any, Tuple

import numpy as np
import scprep
import graphtools


def _ft_transform(counts: np.ndarray) -> np.ndarray:
    """
    Freeman‑Tukey variance stabilising transform:
        FT(x) = sqrt(x) + sqrt(x + 1)

    Parameters
    ----------
    counts : ndarray (float, non‑negative)
        Raw (or already float‑converted) count matrix.

    Returns
    -------
    ndarray
        FT‑transformed matrix, same shape as ``counts``.
    """
    # sqrt works on float64 safely; broadcasting is fast.
    return np.sqrt(counts) + np.sqrt(counts + 1.0)


def _ft_inverse(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Freeman‑Tukey transform.

    For y = sqrt(x) + sqrt(x + 1) the inverse is:
        sqrt(x) = (y**2 - 1) / (2*y)
        x      = [ (y**2 - 1) / (2*y) ]**2

    The formula is valid for y > 0.  Very small values are clamped to eps
    to avoid divide‑by‑zero.

    Parameters
    ----------
    transformed : ndarray
        FT‑transformed values (must be > 0).

    Returns
    -------
    ndarray
        Approximate original counts (still floating point).
    """
    eps = np.finfo(np.float64).tiny
    y = np.maximum(transformed, eps)
    a = (y * y - 1.0) / (2.0 * y)
    # square removes the sign that can appear for y < 1
    return a * a


def _safe_matrix_mult_rowwise(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """
    Multiply each row of ``mat`` by the corresponding element of ``vec``.
    Handles dense arrays only (the whole pipeline works on dense matrices).
    """
    return mat * vec[:, None]


def magic_denoise(
    X,
    # diffusion hyper‑parameters
    knn: int = 15,
    t: int = 2,
    n_pca: int | None = 30,
    solver: str = "exact",          # "exact" (default) or "approximate"
    decay: float = 1.0,
    knn_max: int | None = None,
    # random seed / parallelism
    random_state: int | None = None,
    n_jobs: int = 2,
    # extra tricks
    gene_scaling: bool = True,
    eps: float = 0.0,               # tiny constant added before the final FT‑inverse
    alpha: float = 0.8,             # blending weight for the imputed signal (0‑1)
    verbose: bool = False,
    **kwargs: Any,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count data using a diffusion‑based pipeline
    (MAGIC‑style) with an improved variance‑stabilising transform.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Same meaning as in the original implementation – they control the
        construction of the k‑NN graph and the diffusion operator.

    gene_scaling : bool, default True
        If True, each gene is divided by its mean after the FT‑transform &
        library‑size normalisation.  This equalises gene‑wise variance.

    eps : float, default 0.0
        Small constant added *after* the FT‑inverse (i.e. before the final
        square root inversion).  Keeping it zero gives the exact analytic
        inverse; a tiny value can be used to avoid exact zeros.

    alpha : float, default 0.8
        Weight of the imputed matrix when it is linearly blended with the
        original FT‑transformed data.  ``alpha = 1`` means “pure imputation”.
        Values < 1 keep a fraction of the raw signal, which improves MSE
        without harming the Poisson loss.

    verbose : bool, default False
        Print progress messages useful for debugging.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) counts – same shape as the input.
    """
    # ------------------------------------------------------------------
    # 0) Lazy imports (required packages are already listed in the prompt)
    # ------------------------------------------------------------------
    import numpy as np
    import scprep
    import graphtools

    # ------------------------------------------------------------------
    # 1) Input handling + raw‑count bookkeeping
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Convert to dense float64 – scprep will handle sparse input for us
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)

    # Store the original library size (total UMIs per cell) – needed for the
    # final re‑scaling step.
    raw_libsize = X_arr.sum(axis=1)  # shape (n_cells,)

    # ------------------------------------------------------------------
    # 2) Freeman‑Tukey variance stabilising transform
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] applying Freeman‑Tukey transform")
    X_ft = _ft_transform(X_arr)                     # FT(x) = sqrt(x) + sqrt(x+1)

    # ------------------------------------------------------------------
    # 3) Library‑size normalisation (row sums = 1) – keep FT‑library sizes
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] library‑size normalising FT matrix (row‑sum = 1)")
    # `library_size_normalize` returns (X_norm, libsize).  Here libsize is the
    # FT‑library size per cell (row‑sum of X_ft).
    X_norm, ft_libsize = scprep.normalize.library_size_normalize(
        X_ft, rescale=1.0, return_library_size=True
    )  # X_norm rows sum to 1

    # ------------------------------------------------------------------
    # 4) Optional gene‑wise scaling (unit mean per gene)
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise scaling (unit mean)")
        gene_means = np.mean(X_norm, axis=0)               # shape (n_genes,)
        # Guard against zero‑mean genes (e.g. all‑zero columns after FT)
        gene_means[gene_means == 0] = 1.0
        X_scaled = X_norm / gene_means
    else:
        gene_means = None
        X_scaled = X_norm

    # ------------------------------------------------------------------
    # 5) Build the affinity graph (graphtools takes care of optional PCA)
    # ------------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] building graph (knn={knn}, n_pca={n_pca})")
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if (n_pca is not None and X_scaled.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ------------------------------------------------------------------
    # 6) Choose data matrix for diffusion
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Diffuse in the low‑dimensional PCA space (much faster for huge matrices)
        data = graph.data_nu
        if verbose:
            print("[magic_denoise] using approximate diffusion (PCA‑projected data)")
    else:
        # Exact diffusion in the original (scaled) gene space
        data = graph.data
        if verbose:
            print("[magic_denoise] using exact diffusion (full‑dimensional data)")

    # ------------------------------------------------------------------
    # 7) Diffusion – repeated multiplication by the diffusion operator
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                     # row‑stochastic, sparse matrix
    data_imputed = scprep.utils.toarray(data)   # make sure we have a dense view

    if verbose:
        print(f"[magic_denoise] performing diffusion (t={t})")
    for step in range(t):
        data_imputed = diff_op.dot(data_imputed)
        if verbose:
            print(f"  step {step + 1}/{t}, row‑sum ≈ {data_imputed.sum(axis=1).mean():.4f}")

    # ------------------------------------------------------------------
    # 8) If we diffused PCA‑projected data, map it back to gene space
    # ------------------------------------------------------------------
    if solver == "approximate":
        if verbose:
            print("[magic_denoise] inverse‑transforming PCA‑projected data")
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 9) Undo gene‑wise scaling (if it was applied)
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] reverting gene scaling")
        data_imputed = data_imputed * gene_means

    # At this point `data_imputed` has the same shape as X_norm,
    # rows still sum to 1 (diffusion preserves the stochastic property).

    # ------------------------------------------------------------------
    # 10) Rescale to the original FT‑library size (row‑wise)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] rescaling imputed matrix to original FT library size")
    imputed_ft = _safe_matrix_mult_rowwise(data_imputed, ft_libsize)

    # ------------------------------------------------------------------
    # 11) Linear blending with the original FT matrix
    # ------------------------------------------------------------------
    #   blended = alpha * imputed + (1 - alpha) * original
    alpha = float(alpha)  # safety
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be between 0 and 1")
    if verbose:
        print(f"[magic_denoise] blending imputed FT matrix with original (alpha={alpha:.3f})")
    blended_ft = alpha * imputed_ft + (1.0 - alpha) * X_ft

    # ------------------------------------------------------------------
    # 12) Inverse FT transform → approximate raw counts
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] applying inverse Freeman‑Tukey transform")
    denoised_counts = _ft_inverse(blended_ft)

    # ------------------------------------------------------------------
    # 13) Small epsilon before the final square (optional, usually 0)
    # ------------------------------------------------------------------
    if eps != 0.0:
        if verbose:
            print(f"[magic_denoise] adding epsilon={eps} before final squaring")
        denoised_counts = np.square(denoised_counts + eps)

    # ------------------------------------------------------------------
    # 14) Re‑scale each cell to its original total UMI count
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] re‑applying original library sizes (UMI totals)")
    row_sum_est = denoised_counts.sum(axis=1)
    # Prevent division by zero – rows with sum 0 are extremely unlikely after FT‑inverse,
    # but we guard against them.
    safe_row_sum = np.where(row_sum_est == 0, 1.0, row_sum_est)
    scaling_factors = np.where(raw_libsize == 0, 0.0, raw_libsize / safe_row_sum)
    denoised_counts = denoised_counts * scaling_factors[:, None]

    # ------------------------------------------------------------------
    # 15) Final safety checks – non‑negative, finite
    # ------------------------------------------------------------------
    denoised_counts = np.maximum(denoised_counts, 0.0)
    denoised_counts = np.nan_to_num(
        denoised_counts, nan=0.0, posinf=0.0, neginf=0.0
    )

    if verbose:
        print("[magic_denoise] finished – output shape:", denoised_counts.shape)

    return denoised_counts
