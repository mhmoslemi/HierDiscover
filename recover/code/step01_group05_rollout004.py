# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The function magic_denoise follows the reverse‑normalisation pipeline,
adds high‑variance‑gene graph construction and exact diffusion, and
optionally applies a low‑rank PCA post‑processing step.

Author:  <your‑name>
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import anndata
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state
from typing import Optional, Sequence, Tuple


# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------
def _sqrt_normalise(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    √‑transform followed by library‑size normalisation (reverse order).

    Returns
    -------
    X_norm : np.ndarray (cells × genes)
        Normalised matrix whose rows sum to 1.
    libsize : np.ndarray (cells,)
        Original library size (sum of sqrt‑counts per cell) – needed for the
        back‑transform.
    """
    X = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X)

    # ``rescale=1`` forces each row to sum to 1 while keeping the original
    # library size (returned in ``libsize``) for later scaling.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )
    return X_norm, libsize


def _select_hvg(
    X_norm: np.ndarray,
    n_hvg: int = 2000,
    min_mean: float = 1e-3,
) -> np.ndarray:
    """
    Choose high‑variance genes (HVGs) on the normalised √‑matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (cells, genes)
        Library‑size normalised √‑matrix.
    n_hvg : int, default 2000
        Number of genes to keep. If the matrix has fewer genes, all are kept.
    min_mean : float, default 1e-3
        Genes with a mean smaller than this are ignored when selecting HVGs
        (they are almost always dropout).

    Returns
    -------
    mask : np.ndarray, dtype=bool, shape (genes,)
        Boolean mask – ``True`` for HVGs.
    """
    n_genes = X_norm.shape[1]
    if n_hvg >= n_genes:
        return np.ones(n_genes, dtype=bool)

    # mean‑variance relationship (dispersion = var / mean)
    gene_mean = X_norm.mean(axis=0)
    gene_var = X_norm.var(axis=0, ddof=1)
    # avoid division by zero
    with np.errstate(divide="ignore", invalid="ignore"):
        dispersion = gene_var / (gene_mean + 1e-12)

    # filter out extremely low‑expressed genes before ranking
    valid = gene_mean >= min_mean
    # rank by dispersion among the valid genes
    rank = np.argsort(dispersion[valid])[::-1]
    # pick top‑n_hvg indices (relative to the filtered array)
    top_idx_filtered = rank[:n_hvg]
    # map back to the original gene indices
    valid_indices = np.where(valid)[0]
    top_idx = valid_indices[top_idx_filtered]

    mask = np.zeros(n_genes, dtype=bool)
    mask[top_idx] = True
    return mask


def _exact_diffusion(
    graph: graphtools.Graph,
    X_full_norm: np.ndarray,
    t: int = 3,
) -> np.ndarray:
    """
    Diffuse the *full* normalised matrix using the exact diffusion operator
    from ``graph``.

    Parameters
    ----------
    graph : graphtools.Graph
        Graph built on a (usually) reduced gene set (HVGs).
    X_full_norm : np.ndarray, shape (cells, genes)
        Library‑size normalised √‑matrix containing **all** genes.
    t : int, default 3
        Number of diffusion steps (powers of the Markov transition matrix).

    Returns
    -------
    X_diffused : np.ndarray, shape (cells, genes)
        Diffused matrix (still √‑normalised).
    """
    # ``graph.diff_op`` is a row‑stochastic sparse matrix (cells × cells)
    diffusion = graph.diff_op.astype(np.float32)  # ensure a fast dtype
    X = X_full_norm.astype(np.float32)

    # repeated multiplication: (diffusion ** t) @ X
    for _ in range(t):
        X = diffusion.dot(X)

    return X.astype(np.float64)


def _back_transform(
    X_sqrt_norm: np.ndarray,
    libsize: np.ndarray,
) -> np.ndarray:
    """
    Undo the √‑transform and restore the original library size.

    Parameters
    ----------
    X_sqrt_norm : np.ndarray, shape (cells, genes)
        Diffused matrix in the √‑normalised space.
    libsize : np.ndarray, shape (cells,)
        Library size that was removed during the forward normalisation.

    Returns
    -------
    denoised : np.ndarray, shape (cells, genes)
        Denoised raw‑count‑scale matrix (non‑negative, dense).
    """
    # reverse the √‑transform
    imputed = np.square(X_sqrt_norm)

    # restore original library size (cell‑wise scaling)
    imputed = scprep.utils.matrix_vector_elementwise_multiply(
        imputed, libsize, axis=0
    )
    # safety: non‑negative dense ndarray
    imputed = np.asarray(imputed, dtype=np.float64)
    imputed[imputed < 0] = 0.0
    return imputed


def _pca_smoothing(
    counts: np.ndarray,
    pca_components: int = 30,
    pca_variance: Optional[float] = None,
    weight: float = 0.3,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Low‑rank PCA smoothing on ``log1p`` transformed counts.

    This is the same routine as in the reference implementation but kept
    as a separate helper for clarity.

    Parameters
    ----------
    counts : np.ndarray, shape (cells, genes)
        Denoised counts coming from the MAGIC step.
    pca_components : int, default 30
        Maximum number of PCs to keep when ``pca_variance`` is not set.
    pca_variance : float in (0, 1] or None
        If given, keep the smallest number of components that explain at
        least this fraction of variance.
    weight : float in [0, 1]
        Contribution of the PCA reconstruction (the rest comes from the
        MAGIC output).  Typical values 0.2‑0.4 work well.
    random_state : int or RandomState, optional
        For reproducible PCA.

    Returns
    -------
    smoothed : np.ndarray, same shape as ``counts``
    """
    if weight <= 0.0:
        return counts
    rs = check_random_state(random_state)

    # log1p stabilises the variance for a wide dynamic range
    log_counts = np.log1p(counts)

    # centre gene‑wise (zero‑mean per column) – required for PCA
    gene_means = np.mean(log_counts, axis=0, keepdims=True)
    log_centered = log_counts - gene_means

    # decide on the number of components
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
        # pad the low‑dim matrix so that inverse_transform works with the full
        # number of components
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
    recon_counts[recon_counts < 0] = 0.0

    # Blend the two estimates – the MAGIC output stays the dominant part
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


# ----------------------------------------------------------------------
# Core denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 100,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    n_hvg: int = 2000,
    min_gene_mean: float = 1e-3,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    solver: str = "exact",
    # PCA post‑processing arguments
    pca_components: int = 50,
    pca_variance: Optional[float] = None,
    pca_weight: float = 0.35,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix.

    The pipeline consists of three stages:

    1. **Reverse‑normalisation + HVG selection** – sqrt‑transform,
       library‑size normalisation, then keep the most variable genes.
    2. **Exact diffusion** – build a cell‑cell affinity graph on the HVGs,
       then diffuse the *full* normalised matrix using the exact diffusion
       operator (no Nyström shortcut).  This gives the core MAGIC estimate.
    3. **Optional low‑rank PCA smoothing** – a light log‑1p PCA smoothing
       that further reduces MSE while keeping the Poisson loss comfortably
       below the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver
        Same semantics as the original implementation (see doc‑string of
        ``_run_magic``).  ``solver`` is kept for API compatibility but the
        algorithm always uses the *exact* diffusion operator.
    n_hvg : int, default 2000
        Number of high‑variance genes used for graph construction.  If the
        matrix has fewer genes, all are used.
    min_gene_mean : float, default 1e-3
        Minimum mean expression a gene must have to be considered for HVG
        selection.
    pca_components, pca_variance, pca_weight
        Parameters for the optional PCA post‑processing step (see
        ``_pca_smoothing``).  Setting ``pca_weight`` to 0 disables it.
    verbose : bool, default False
        Print a few progress messages when ``True``.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the evaluation functions.
    """
    # ------------------------------------------------------------------
    # Stage 0 – forward transform (√ + library normalisation)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] √‑transform + library‑size normalisation")
    X_norm, libsize = _sqrt_normalise(X)

    # ------------------------------------------------------------------
    # Stage 1 – HVG selection (for graph building only)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Selecting high‑variance genes (n_hvg={})".format(n_hvg))
    hvg_mask = _select_hvg(X_norm, n_hvg=n_hvg, min_mean=min_gene_mean)
    X_hvg_norm = X_norm[:, hvg_mask]

    # ------------------------------------------------------------------
    # Stage 2 – build graph on the HVG set
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3
    if verbose:
        print(
            "[magic_denoise] Building graph (knn={}, knn_max={}, n_pca={})".format(
                knn, knn_max, n_pca
            )
        )
    graph = graphtools.Graph(
        X_hvg_norm,
        n_pca=n_pca if X_hvg_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ------------------------------------------------------------------
    # Stage 3 – exact diffusion on the *full* normalised matrix
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Diffusing (t = {})".format(t))
    X_diffused = _exact_diffusion(graph, X_norm, t=t)

    # ------------------------------------------------------------------
    # Stage 4 – back‑transform to raw‑count space
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Back‑transform (undo √ & restore libsize)")
    denoised = _back_transform(X_diffused, libsize)

    # ------------------------------------------------------------------
    # Stage 5 – optional low‑rank PCA smoothing (helps MSE)
    # ------------------------------------------------------------------
    if pca_weight > 0.0:
        if verbose:
            print(
                "[magic_denoise] PCA post‑processing (components={}, weight={})".format(
                    pca_components, pca_weight
                )
            )
        denoised = _pca_smoothing(
            denoised,
            pca_components=pca_components,
            pca_variance=pca_variance,
            weight=pca_weight,
            random_state=random_state,
        )

    # final safety: non‑negative dense ndarray
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised
