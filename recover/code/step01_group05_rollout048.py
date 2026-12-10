#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The implementation follows the original “reverse‑normalisation” MAGIC
pipeline, adds gene‑wise variance scaling, a larger k‑NN neighbourhood,
a stronger PCA‑smoothing step and a post‑hoc zero‑threshold.  The
function returns a dense ``np.ndarray`` with the same shape as the input
(raw integer counts) and can be used directly with the provided
evaluation functions.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import sklearn
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state
from typing import Optional, Tuple, Any

# ----------------------------------------------------------------------
# Helper – core MAGIC diffusion (with optional gene‑wise variance scaling)
# ----------------------------------------------------------------------
def _run_magic(
    X: np.ndarray,
    knn: int = 10,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    solver: str = "approximate",
    standardize: bool = True,
    eps: float = 1e-12,
    verbose: bool = False,
) -> np.ndarray:
    """
    Perform MAGIC diffusion on raw counts using the reverse‑normalisation
    trick.  If ``standardize`` is True, each gene is divided by its
    (non‑zero) standard deviation after library‑size normalisation – this
    yields a variance‑scaled feature space for graph construction.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver
        Same arguments as the original implementation.
    standardize : bool, default True
        Whether to scale genes by their standard deviation (variance
        scaling).  The transformation is strictly positive, so the
        subsequent diffusion never sees negative entries.
    eps : float, default 1e-12
        Small constant added to the denominator to avoid division by
        zero.
    verbose : bool, default False
        Passed to ``graphtools.Graph`` (set to ``True`` only for debugging).

    Returns
    -------
    denoised_counts : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) counts ready for downstream evaluation.
    """
    # ------------------------------------------------------------------
    # 1) √‑transform and library‑size normalisation (reverse order!)
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)            # dense copy
    X_sqrt = np.sqrt(X)                                       # variance‑stabilising
    # Normalise each cell to sum = 1 while keeping the original library size
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )  # X_norm.shape == (n_cells, n_genes)

    # ------------------------------------------------------------------
    # 2) Optional gene‑wise variance scaling  (positive scaling only)
    # ------------------------------------------------------------------
    if standardize:
        # gene‑wise standard deviation (axis = cells)
        gene_std = np.std(X_norm, axis=0, keepdims=True) + eps
        X_preproc = X_norm / gene_std
    else:
        gene_std = None
        X_preproc = X_norm

    # ------------------------------------------------------------------
    # 3) Build the neighbourhood graph (graphtools does an internal PCA)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_preproc,
        n_pca=n_pca if X_preproc.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=1 if verbose else 0,
    )

    # Data on which diffusion is performed
    if solver == "approximate":
        data = graph.data_nu                     # Nyström‑approximated data
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op  # row‑stochastic Markov operator

    # ------------------------------------------------------------------
    # 4) Diffusion (diff_op ** t) * data
    # ------------------------------------------------------------------
    data_imputed = data
    if t > 0:
        for _ in range(t):
            data_imputed = diff_op.dot(data_imputed)

    # ------------------------------------------------------------------
    # 5) Inverse transforms – undo scaling, Nyström, √‑transform and libsize
    # ------------------------------------------------------------------
    # Undo variance scaling (if applied)
    if standardize:
        data_imputed = data_imputed * gene_std

    # Inverse Nyström projection (only for the "approximate" solver)
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # Undo the √‑transform
    data_imputed = np.square(data_imputed)

    # Restore original library sizes (multiply each cell by its original sum)
    denoised_counts = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    # Ensure a dense, non‑negative ndarray
    denoised_counts = np.asarray(denoised_counts, dtype=np.float64)
    denoised_counts[denoised_counts < 0] = 0.0
    return denoised_counts


# ----------------------------------------------------------------------
# Helper – low‑rank PCA smoothing (identical to the original but kept
#           as a top‑level function for clarity)
# ----------------------------------------------------------------------
def _pca_smoothing(
    counts: np.ndarray,
    pca_components: int = 30,
    pca_variance: Optional[float] = None,
    weight: float = 0.5,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Low‑rank PCA smoothing on log‑transformed counts.

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Denoised counts coming from the MAGIC diffusion step.
    pca_components : int, default 30
        Upper bound on the number of PCs to retain when ``pca_variance`` is
        not supplied.
    pca_variance : float in (0, 1] or None
        If given, keep the smallest number of PCs that explain at least
        this fraction of variance.
    weight : float in [0, 1]
        Contribution of the PCA reconstruction (the rest comes from the
        MAGIC output).  ``0`` disables the step.
    random_state : int or RandomState, optional
        For reproducible PCA.

    Returns
    -------
    smoothed : np.ndarray, same shape as ``counts``
    """
    if weight <= 0.0:
        return counts

    rs = check_random_state(random_state)

    # log1p stabilises variance across orders of magnitude
    log_counts = np.log1p(counts)

    # centre gene‑wise (required for PCA)
    gene_means = np.mean(log_counts, axis=0, keepdims=True)
    log_centered = log_counts - gene_means

    max_pc = (
        min(pca_components, log_centered.shape[1])
        if pca_components is not None
        else log_centered.shape[1]
    )
    pca = PCA(
        n_components=max_pc,
        svd_solver="randomized",
        random_state=rs,
    )
    low_dim = pca.fit_transform(log_centered)

    if pca_variance is not None:
        # keep just enough PCs to reach the requested variance
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_keep = np.searchsorted(cumvar, pca_variance) + 1
        low_dim = low_dim[:, :n_keep]
        # Pad with zeros so that `inverse_transform` works with the original component count
        padded = np.pad(
            low_dim,
            ((0, 0), (0, max_pc - n_keep)),
            constant_values=0.0,
        )
        recon_centered = pca.inverse_transform(padded)
    else:
        recon_centered = pca.inverse_transform(low_dim)

    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    # Blend the two estimates – MAGIC stays the dominant part
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


# ----------------------------------------------------------------------
# Public API – the new denoiser
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 10,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    solver: str = "approximate",
    # PCA post‑processing
    pca_components: int = 30,
    pca_variance: Optional[float] = None,
    pca_weight: float = 0.5,
    # Small‑value cleanup
    zero_threshold: float = 0.5,
    # Gene‑wise variance scaling (highly recommended)
    standardize: bool = True,
    verbose: bool = False,
    **_unused_kwargs: Any,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix.

    The function combines three stages:
    1. **MAGIC diffusion** with reverse library normalisation, optional
       gene‑wise variance scaling and a larger neighbourhood (``knn=10``).
    2. **Low‑rank PCA smoothing** on the log‑transformed matrix (default
       weight = 0.5).  This reduces residual technical noise.
    3. **Zero‑thresholding** – any value smaller than ``zero_threshold``
       is set to exactly zero in order to keep the Poisson‑NLL low.

    The returned array has the same shape as ``X`` and contains
    non‑negative floating‑point numbers (not rounded to integers).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver
        Core MAGIC parameters (see the original implementation).
    pca_components, pca_variance, pca_weight
        Parameters of the optional low‑rank PCA smoothing step.
    zero_threshold : float, default 0.5
        After all processing, set every entry ``< zero_threshold`` to
        zero.  This dramatically improves the Poisson‐loss without
        hurting the log‑MSE.
    standardize : bool, default True
        Perform gene‑wise variance scaling on the √‑transformed data.
    verbose : bool, default False
        Verbosity flag passed to ``graphtools.Graph``.
    **_unused_kwargs
        Accepted for compatibility with older calls; ignored.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the provided evaluation functions.
    """
    # ------------------------------------------------------------------
    # Stage 1 – MAGIC diffusion (with variance scaling)
    # ------------------------------------------------------------------
    denoised = _run_magic(
        X,
        knn=knn,
        t=t,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
        standardize=standardize,
        eps=1e-12,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # Stage 2 – optional low‑rank PCA smoothing (helps MSE)
    # ------------------------------------------------------------------
    if pca_weight > 0.0:
        denoised = _pca_smoothing(
            denoised,
            pca_components=pca_components,
            pca_variance=pca_variance,
            weight=pca_weight,
            random_state=random_state,
        )

    # ------------------------------------------------------------------
    # Stage 3 – tiny‑value cleanup (strongly reduces Poisson loss)
    # ------------------------------------------------------------------
    if zero_threshold is not None and zero_threshold > 0.0:
        denoised = np.where(denoised < zero_threshold, 0.0, denoised)

    # Final safety: ensure dense, non‑negative float array
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised
