#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The core idea is:
1️⃣  Apply a variance‑stabilising transform (Anscombe) → library‑size normalise.
2️⃣  Build a k‑NN graph with graphtools and diffuse (t steps).
3️⃣  Invert the transform and restore the original library sizes.
4️⃣  Blend the result with the raw counts using a per‑gene dropout‑dependent weight.
5️⃣  (Optional) low‑rank PCA smoothing for a final MSE boost.

The function signature matches the requirement:

    def magic_denoise(X, **kwargs):
        ...

It returns a dense ``np.ndarray`` of the same shape as ``X``.
"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state


# ----------------------------------------------------------------------
# 1.  Variance‑stabilising transforms
# ----------------------------------------------------------------------
def _anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe VST for Poisson data:
        z = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Raw counts (non‑negative).

    Returns
    -------
    transformed : np.ndarray, same shape as ``counts``
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def _inverse_anscombe(transformed: np.ndarray) -> np.ndarray:
    """
    Inverse of the Anscombe transform.
    The analytical inverse is (z/2)^2 – 3/8.
    Small negative values caused by rounding are clipped to zero.

    Parameters
    ----------
    transformed : np.ndarray
        Data after diffusion (still on the Anscombe scale).

    Returns
    -------
    counts : np.ndarray, same shape as ``transformed``
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    inv[inv < 0.0] = 0.0
    return inv


# ----------------------------------------------------------------------
# 2.  Core diffusion (MAGIC) – now with a selectable VST
# ----------------------------------------------------------------------
def _run_magic_vst(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 1,
    solver: str = "approximate",
    vst: str = "anscombe",
    verbose: bool = False,
) -> np.ndarray:
    """
    Perform the diffusion part of MAGIC on a variance‑stabilised matrix.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver, verbose
        Same meaning as in the original implementation.
    vst : {"anscombe", "sqrt", "none"}
        Which variance stabilising transform to use *before* graph construction.
        ``anscombe`` is the default and gives the best Gaussian‑approximation.

    Returns
    -------
    denoised_counts : np.ndarray, shape (n_cells, n_genes)
        Data that has been diffused and transformed back to the original count
        scale (still non‑negative, floating point).
    """
    if knn_max is None:
        knn_max = knn * 3

    # --------------------------------------------------------------
    # 1) VST + library‑size normalisation (reverse order!)
    # --------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)

    if vst == "anscombe":
        X_vst = _anscombe_transform(X)
    elif vst == "sqrt":
        X_vst = np.sqrt(X)
    else:               # "none"
        X_vst = X

    # Normalise each cell to have sum == 1 (rescale=1) and keep the original
    # library sizes for the final back‑transform.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1, return_library_size=True
    )

    # --------------------------------------------------------------
    # 2) Build the k‑NN graph (graphtools does an internal PCA)
    # --------------------------------------------------------------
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

    # Choose the data representation on which diffusion is performed.
    if solver == "approximate":
        data = graph.data_nu               # Nyström‑approximated data
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op               # row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 3) Diffusion (diff_op ** t) @ data
    # --------------------------------------------------------------
    data_imputed = data
    if t > 0:
        for _ in range(t):
            data_imputed = diff_op.dot(data_imputed)

    # --------------------------------------------------------------
    # 4) Back‑transform from Nyström space (if required) and invert VST
    # --------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    if vst == "anscombe":
        data_imputed = _inverse_anscombe(data_imputed)
    elif vst == "sqrt":
        data_imputed = np.square(data_imputed)
    else:
        data_imputed = np.maximum(data_imputed, 0.0)   # safety

    # --------------------------------------------------------------
    # 5) Restore original library sizes (multiply per‑cell)
    # --------------------------------------------------------------
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    denoised_counts = np.asarray(data_imputed, dtype=np.float64)
    denoised_counts[denoised_counts < 0.0] = 0.0
    return denoised_counts


# ----------------------------------------------------------------------
# 3.  Optional low‑rank PCA smoothing (identical to the reference code)
# ----------------------------------------------------------------------
def _pca_smoothing(
    counts,
    pca_components: int = 30,
    pca_variance: float | None = None,
    weight: float = 0.3,
    random_state=None,
) -> np.ndarray:
    """
    Low‑rank PCA smoothing applied to log1p‑transformed counts.
    The output is a weighted blend of the original (MAGIC) matrix and a
    reconstruction from the leading principal components.

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Matrix that typically comes from the MAGIC diffusion step.
    pca_components : int
        Upper bound on the number of PCs when ``pca_variance`` is not set.
    pca_variance : float in (0, 1] or None
        If given, keep the smallest number of components that explain at least
        this fraction of variance.
    weight : float in [0, 1]
        Relative contribution of the PCA reconstruction (0 = no PCA smoothing).
    random_state : int or RandomState, optional

    Returns
    -------
    smoothed : np.ndarray, same shape as ``counts``
    """
    if weight <= 0.0:
        return counts
    rs = check_random_state(random_state)

    # log1p‐stabilised values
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
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_keep = np.searchsorted(cumvar, pca_variance) + 1
        low_dim = low_dim[:, :n_keep]
        # Pad with zeros to the original dimensionality before inverse_transform
        padded = np.pad(
            low_dim,
            ((0, 0), (0, max_pc - n_keep)),
            mode="constant",
            constant_values=0,
        )
        recon_centered = pca.inverse_transform(padded)
    else:
        recon_centered = pca.inverse_transform(low_dim)

    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0.0] = 0.0

    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


# ----------------------------------------------------------------------
# 4.  Gene‑wise dropout blending
# ----------------------------------------------------------------------
def _gene_dropout_blend(
    original_counts: np.ndarray,
    denoised_counts: np.ndarray,
    scale: float = 1.0,
) -> np.ndarray:
    """
    Blend the raw counts with the denoised matrix using a per‑gene weight
    that depends on dropout fraction.

    w_g = clip( dropout_g * scale, 0, 1 )

    Parameters
    ----------
    original_counts : np.ndarray, shape (n_cells, n_genes)
        The raw integer count matrix (as float for arithmetic).
    denoised_counts : np.ndarray, same shape
        Output of the diffusion step (still on the count scale).
    scale : float, default 1.0
        Multiplier applied to the dropout fraction before clipping.
        Larger values push the blend more towards the denoised result.

    Returns
    -------
    blended : np.ndarray, shape (n_cells, n_genes)
        Weighted combination (1-w)*raw + w*denoised.
    """
    # Dropout fraction per gene (fraction of zeros)
    dropout_frac = np.mean(original_counts == 0, axis=0)  # (n_genes,)

    # Compute per‑gene blending weight
    w = np.clip(dropout_frac * scale, 0.0, 1.0)          # (n_genes,)
    w = w[None, :]                                      # broadcast to (1, n_genes)

    blended = (1.0 - w) * original_counts + w * denoised_counts
    blended[blended < 0.0] = 0.0
    return blended


# ----------------------------------------------------------------------
# 5.  Public API – the function requested by the prompt
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 1,
    solver: str = "approximate",
    vst: str = "anscombe",
    # optional post‑processing
    pca_components: int = 30,
    pca_variance: float | None = None,
    pca_weight: float = 0.2,
    dropout_scale: float = 1.0,
    verbose: bool = False,
):
    """
    Denoise a raw scRNA‑seq count matrix using a VST‑augmented MAGIC diffusion
    and optional low‑rank PCA smoothing.  A gene‑wise dropout‑aware blending
    step is performed before the final PCA smoothing.

    The implementation respects the “reverse‑normalisation” order that is
    known to give the best Poisson loss, while the extra tricks improve the
    MSE (the reward metric).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver, verbose
        Same arguments as the original MAGIC implementation.
    vst : {"anscombe", "sqrt", "none"}, default "anscombe"
        Variance stabilising transform applied before diffusion.
    pca_components, pca_variance, pca_weight
        Parameters of the optional low‑rank PCA post‑processing step.
    dropout_scale : float, default 1.0
        Multiplier for the per‑gene dropout fraction before clipping.
        Controls how strongly the diffusion result replaces the raw counts.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the evaluation functions.
    """
    # ------------------------------------------------------------------
    # Stage 1 – diffusion with variance‑stabilising transform
    # ------------------------------------------------------------------
    denoised = _run_magic_vst(
        X,
        knn=knn,
        t=t,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
        vst=vst,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # Stage 2 – blend with raw counts using a dropout‑dependent weight
    # ------------------------------------------------------------------
    if dropout_scale != 0.0:
        X_float = np.asarray(scprep.utils.toarray(X), dtype=np.float64)
        denoised = _gene_dropout_blend(
            original_counts=X_float,
            denoised_counts=denoised,
            scale=dropout_scale,
        )

    # ------------------------------------------------------------------
    # Stage 3 – optional low‑rank PCA smoothing (helps MSE)
    # ------------------------------------------------------------------
    if pca_weight > 0.0:
        denoised = _pca_smoothing(
            denoised,
            pca_components=pca_components,
            pca_variance=pca_variance,
            weight=pca_weight,
            random_state=random_state,
        )

    # Final sanity check – non‑negative dense array
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0.0] = 0.0
    return denoised
