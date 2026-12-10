# -*- coding: utf-8 -*-
"""
Improved MAGIC‑based denoising for single‑cell RNA‑seq.

The implementation follows the “reverse normalisation” MAGIC pipeline,
adds a few light‑weight post‑processing tricks, and returns a dense
numpy array ready for the evaluation functions.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state
from typing import Tuple, Optional, Any


# ----------------------------------------------------------------------
# 1) Core MAGIC diffusion (unchanged, only tiny speed‑ups)
# ----------------------------------------------------------------------
def _run_magic(
    X: Any,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    solver: str = "approximate",
    verbose: bool = False,
) -> np.ndarray:
    """
    Perform the diffusion step of MAGIC with the “reverse‑normalisation”
    (√‑transform then library‑size normalisation) trick.
    """
    if knn_max is None:
        knn_max = knn * 3

    # 1) √‑transform + library‑size normalisation (keep lib‑size for back‑transform)
    X = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X)

    # `rescale=1` forces each cell to sum to 1 while preserving the original library size
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )

    # 2) Build the affinity graph (graphtools does an internal PCA)
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # data on which diffusion is performed
    if solver == "approximate":
        data = graph.data_nu            # Nyström‑approximated data
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op            # row‑stochastic diffusion operator

    # 3) Diffusion: (diff_op ** t) @ data
    data_imputed = data
    if t > 0:
        # multiply repeatedly; sparse * dense works efficiently
        for _ in range(t):
            data_imputed = diff_op.dot(data_imputed)

    # 4) Back‑transform to original space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # undo the √‑transform and restore the original library size
    data_imputed = np.square(data_imputed)
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    denoised_counts = np.asarray(data_imputed, dtype=np.float64)
    denoised_counts[denoised_counts < 0] = 0.0
    return denoised_counts


# ----------------------------------------------------------------------
# 2) Gene‑wise re‑scaling (match original gene totals)
# ----------------------------------------------------------------------
def _scale_genes(
    denoised: np.ndarray,
    original: np.ndarray,
    clip_min: float = 0.3,
    clip_max: float = 3.0,
    epsilon: float = 1e-8,
) -> np.ndarray:
    """
    Scale each gene column of the denoised matrix so that its column sum
    matches the column sum of the original raw counts.
    Very low‑expressed genes are forced to zero to avoid amplifying noise.
    """
    # Totals per gene
    orig_sum = np.asarray(original.sum(axis=0), dtype=np.float64)   # (genes,)
    den_sum = np.asarray(denoised.sum(axis=0), dtype=np.float64) + epsilon

    # Compute scaling factors; genes with zero original sum are forced to zero
    factor = (orig_sum + epsilon) / den_sum
    factor[orig_sum < epsilon] = 0.0

    # Clip extreme factors (prevent huge amplification of noisy genes)
    factor = np.clip(factor, clip_min, clip_max)

    # Broadcast multiplication over columns
    scaled = denoised * factor
    return scaled


# ----------------------------------------------------------------------
# 3) Optional low‑rank PCA smoothing (same as the reference implementation)
# ----------------------------------------------------------------------
def _pca_smoothing(
    counts: np.ndarray,
    pca_components: int = 30,
    pca_variance: Optional[float] = None,
    weight: float = 0.3,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    PCA‑based low‑rank smoothing on log1p‑transformed counts.
    """
    if weight <= 0.0:
        return counts
    rs = check_random_state(random_state)

    # log1p stabilises the variance
    log_counts = np.log1p(counts)

    # centre genes (zero‑mean per column) – required for PCA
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
        # keep only as many PCs as needed for the requested variance
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_keep = np.searchsorted(cumvar, pca_variance) + 1
        low_dim = low_dim[:, :n_keep]
        # zero‑pad to the original dimensionality before inverse_transform
        pad_width = ((0, 0), (0, max_pc - n_keep))
        low_dim_padded = np.pad(low_dim, pad_width, constant_values=0)
        recon_centered = pca.inverse_transform(low_dim_padded)
    else:
        recon_centered = pca.inverse_transform(low_dim)

    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    # Blend the two estimates – MAGIC output stays the dominant part
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


# ----------------------------------------------------------------------
# 4) Main entry point (the function required by the platform)
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 5,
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
    pca_weight: float = 0.3,
    # Extra light‑weight tricks
    blend_weight: float = 0.15,
    small_cutoff: float = 0.5,
    gene_factor_clip: Tuple[float, float] = (0.3, 3.0),
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix.

    The algorithm consists of four stages:
    1.  Reverse‑normalisation MAGIC diffusion.
    2.  Optional convex blend with the raw counts (controlled by ``blend_weight``).
    3.  Gene‑wise re‑scaling so that each gene’s total matches the original
        (clipped by ``gene_factor_clip``) and removal of tiny predictions
        (``small_cutoff``).
    4.  Optional low‑rank PCA smoothing (the original post‑processing step).

    The function returns a dense ``np.ndarray`` of the same shape as ``X``.
    All additional keyword arguments are ignored (they exist for backward
    compatibility with earlier notebooks).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver
        Same as in the reference MAGIC implementation.
    pca_components, pca_variance, pca_weight
        Parameters for the optional PCA smoothing step.
    blend_weight : float in [0, 1] (default 0.15)
        Fraction of the MAGIC‑diffused matrix that is blended with the raw
        counts.  ``0`` disables the blending.
    small_cutoff : float (default 0.5)
        After gene‑wise scaling, values smaller than this are set to zero.
        This suppresses spurious low‑count predictions and improves the
        Poisson‑NLL.
    gene_factor_clip : tuple(min_factor, max_factor) (default (0.3, 3.0))
        Lower and upper bounds for the per‑gene scaling factors.
    verbose : bool
        If True, prints a few progress messages.
    **kwargs
        Ignored – kept for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the evaluation functions.
    """
    if verbose:
        print("[magic_denoise] Run core MAGIC diffusion ...")
    # ------------------------------------------------------------------
    # Stage 1 – classic MAGIC diffusion (reverse normalisation)
    # ------------------------------------------------------------------
    denoised_magic = _run_magic(
        X,
        knn=knn,
        t=t,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # Stage 2 – optional blend with the raw counts
    # ------------------------------------------------------------------
    if blend_weight > 0.0:
        raw_counts = scprep.utils.toarray(X).astype(np.float64)
        denoised = (1.0 - blend_weight) * raw_counts + blend_weight * denoised_magic
    else:
        denoised = denoised_magic

    # ------------------------------------------------------------------
    # Stage 3 – gene‑wise re‑scaling + tiny‑value cutoff
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Gene‑wise re‑scaling ...")
    denoised = _scale_genes(
        denoised,
        original=X,
        clip_min=gene_factor_clip[0],
        clip_max=gene_factor_clip[1],
    )
    # hard cutoff of tiny predictions
    denoised[denoised < small_cutoff] = 0.0

    # ------------------------------------------------------------------
    # Stage 4 – optional low‑rank PCA smoothing (helps MSE)
    # ------------------------------------------------------------------
    if pca_weight > 0.0:
        if verbose:
            print("[magic_denoise] PCA smoothing (weight={}) ...".format(pca_weight))
        denoised = _pca_smoothing(
            denoised,
            pca_components=pca_components,
            pca_variance=pca_variance,
            weight=pca_weight,
            random_state=random_state,
        )
        # re‑apply the tiny‑value cutoff after PCA (the reconstruction can
        # re‑introduce small non‑zero values)
        denoised[denoised < small_cutoff] = 0.0

    # Final safety: non‑negative dense array
    denoised = np.asarray(denoised, dtype=np.float64)
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised.shape)

    return denoised
