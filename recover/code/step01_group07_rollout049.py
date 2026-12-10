#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The implementation follows the reference MAGIC algorithm but
adds a log1p variance‑stabilising transform (instead of sqrt) and
tunes the graph‑construction / diffusion hyper‑parameters for lower
MSE while keeping the Poisson loss under the required threshold.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
from typing import Literal, Tuple, Optional


# ----------------------------------------------------------------------
# Helper functions – kept at module level (no closures)
# ----------------------------------------------------------------------
def _apply_vst(X: np.ndarray, method: Literal["sqrt", "log1p"]) -> np.ndarray:
    """Apply a variance‑stabilising transform."""
    if method == "sqrt":
        return np.sqrt(X)
    if method == "log1p":
        # X is already normalised to sum‑to‑target (usually 1.0)
        return np.log1p(X)
    raise ValueError(f"Unsupported vst method '{method}'. Use 'sqrt' or 'log1p'.")


def _inverse_vst(Y: np.ndarray, method: Literal["sqrt", "log1p"]) -> np.ndarray:
    """Inverse of the VST used in :func:`_apply_vst`."""
    if method == "sqrt":
        return np.square(Y)
    if method == "log1p":
        # np.expm1(log1p(x)) == x  (numerically stable)
        return np.expm1(Y)
    raise ValueError(f"Unsupported vst method '{method}'. Use 'sqrt' or 'log1p'.")


def _rowwise_multiply(X: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Multiply each row of X by the corresponding entry of vec."""
    # vec is (n_cells,); broadcasting via newaxis is fast and NumPy‑friendly
    return X * vec[:, np.newaxis]


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 3,
    n_pca: Optional[int] = None,
    solver: Literal["approximate", "exact"] = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    ensemble: bool = True,
    threshold: float = 0.0,
    vst: Literal["sqrt", "log1p"] = "log1p",
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 20
        Number of neighbours for the k‑NN graph.
    t : int, default 3
        Maximum diffusion step.  If ``ensemble=True`` the result is the
        average of steps 1…t.
    n_pca : int or None, default None
        Number of PCs used inside the graph.  If ``None`` we fall back to
        ``min(100, n_genes)``.
    solver : {"approximate", "exact"}, default "approximate"
        Diffuse either the low‑rank representation (fast) or the full
        feature matrix.
    decay : float, default 1.0
        Exponential decay applied to the affinity kernel.
    knn_max : int or None, default None
        Upper bound on the number of neighbours examined when building
        the graph.  If ``None`` it is set to ``knn * 5``.
    random_state : int or None, default None
        Seed for stochastic parts of the graph construction.
    n_jobs : int, default 2
        Number of threads used inside graphtools.
    verbose : bool, default False
        Print basic diagnostics.
    ensemble : bool, default True
        Average diffusions from step 1 to t (recommended).
    threshold : float, default 0.0
        Soft‑threshold applied after the inverse transform; values below
        ``threshold`` are set to zero.
    vst : {"sqrt", "log1p"}, default "log1p"
        Variance‑stabilising transform applied **before** graph
        construction.  ``log1p`` matches the evaluation MSE transform and
        usually yields a lower error.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix – same shape as the input.
    """
    # ------------------------------------------------------------------
    # 0. Local imports – keep import time low for the notebook environment
    # ------------------------------------------------------------------
    import warnings

    warnings.filterwarnings("ignore", category=RuntimeWarning)

    # ------------------------------------------------------------------
    # 1. Convert to dense float64 array (required by graphtools)
    # ------------------------------------------------------------------
    X_dense = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2. Library‑size normalisation (to a constant per cell)
    # ------------------------------------------------------------------
    # Normalise each cell to sum = 1.0.  The original library sizes are
    # stored in ``libsize`` so that we can map the denoised data back to
    # a count‑scale later.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_dense, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 3. Variance‑stabilising transform (sqrt or log1p)
    # ------------------------------------------------------------------
    X_pre = _apply_vst(X_norm, vst)

    # ------------------------------------------------------------------
    # 4. Determine number of PCs for the graph
    # ------------------------------------------------------------------
    if n_pca is None:
        # Use up to 100 PCs, but never more than the gene dimension.
        n_pca = min(100, X_pre.shape[1])
    elif X_pre.shape[1] <= n_pca:
        n_pca = None  # skip PCA if genes fewer than requested PCs

    # ------------------------------------------------------------------
    # 5. Build the affinity graph
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 5

    graph = graphtools.Graph(
        X_pre,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op  # sparse (n_cells, n_cells) Markov matrix

    # ------------------------------------------------------------------
    # 6. Choose which representation to diffuse
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_to_diffuse = graph.data_nu  # low‑rank (cells × n_pca)
    else:  # exact diffusion of the full pre‑processed matrix
        data_to_diffuse = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 7. Diffusion (ensemble of steps 1…t if requested)
    # ------------------------------------------------------------------
    if t < 1:
        raise ValueError("`t` must be >= 1")

    if ensemble:
        cur = diff_op @ data_to_diffuse                      # step 1
        imputed_sum = cur.copy()
        for step in range(2, t + 1):
            cur = diff_op @ cur                               # step k
            imputed_sum += cur
        data_imputed = imputed_sum / float(t)
    else:
        cur = data_to_diffuse
        for _ in range(t):
            cur = diff_op @ cur
        data_imputed = cur

    # Ensure dense representation for the subsequent steps
    data_imputed = scprep.utils.toarray(data_imputed)

    # ------------------------------------------------------------------
    # 8. Inverse low‑rank transform (only needed for the approximate path)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 9. Inverse the variance‑stabilising transform
    # ------------------------------------------------------------------
    data_imputed = _inverse_vst(data_imputed, vst)

    # Numerical artefacts can produce tiny negatives – clip them.
    np.maximum(data_imputed, 0.0, out=data_imputed)

    # ------------------------------------------------------------------
    # 10. Soft‑thresholding (optional)
    # ------------------------------------------------------------------
    if threshold > 0.0:
        data_imputed[data_imputed < threshold] = 0.0

    # ------------------------------------------------------------------
    # 11. Restore original library sizes (return to a count‑scale)
    # ------------------------------------------------------------------
    denoised = _rowwise_multiply(data_imputed, libsize)

    # ------------------------------------------------------------------
    # 12. Verbose diagnostics (useful for debugging)
    # ------------------------------------------------------------------
    if verbose:
        n_cells, n_genes = X_dense.shape
        print("[magic_denoise] Input    :", n_cells, "cells ×", n_genes, "genes")
        print("[magic_denoise] VST      :", vst)
        print("[magic_denoise] knn      :", knn, "(knn_max =", knn_max, ")")
        print("[magic_denoise] n_pca    :", n_pca if n_pca is not None else "None (no PCA)")
        print("[magic_denoise] diffusion steps (t) :", t, "(ensemble =", ensemble, ")")
        print("[magic_denoise] graph vertices :", graph.n_vertices)
        print("[magic_denoise] graph features :", graph.n_features)
        print("[magic_denoise] diff_op nnz   :", diff_op.nnz)
        print("[magic_denoise] post‑diffusion sum :", denoised.sum())
        print("[magic_denoise] final min/max   :", denoised.min(), denoised.max())

    return denoised
