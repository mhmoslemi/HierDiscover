# -*- coding: utf-8 -*-
"""Improved MAGIC‑style denoising for scRNA‑seq counts.

The function `magic_denoise` follows the “reverse‑normalisation” pipeline
described in the benchmark, but fixes the library‑size back‑transform and
adds a few robustness tweaks that improve MSE while preserving the Poisson
constraint.

All helper functions are defined at module level (no closures) and only
numpy / scipy / scikit‑learn / graphtools / scprep / scanpy are used.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.normalize
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state

# ----------------------------------------------------------------------
# Helper: exact back‑transform after diffusion
# ----------------------------------------------------------------------
def _run_magic_scaled(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 100,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 1,
    solver: str = "approximate",
    verbose: bool = False,
):
    """
    Core MAGIC diffusion with **exact library‑size back‑transform**.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver, verbose
        Same semantics as the reference implementation.
    Returns
    -------
    denoised_counts : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 1) √‑transform + library‑size normalisation (reverse order!)
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)

    # original library size per cell (sum of raw counts)
    libsize_counts = X.sum(axis=1).astype(np.float64)  # shape (n_cells,)

    # √‑transform
    X_sqrt = np.sqrt(X)

    # normalise √‑counts so each cell sums to 1 (store the √‑library size only for safety)
    libsize_sqrt = X_sqrt.sum(axis=1, keepdims=True)  # (n_cells, 1)
    # avoid division by zero – cells with no reads stay all‑zero
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt

    # ------------------------------------------------------------------
    # 2) Build the k‑NN graph (graphtools does an internal PCA)
    # ------------------------------------------------------------------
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
        data = graph.data_nu  # Nyström‑approximated low‑dim representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op  # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 3) Diffusion: (diff_op ** t) @ data
    # ------------------------------------------------------------------
    data_imputed = data
    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # ------------------------------------------------------------------
    # 4) Re‑normalise rows to a strict sum‑one (correct Nyström drift)
    # ------------------------------------------------------------------
    # works for both dense and sparse matrices
    row_sum = np.array(data_imputed.sum(axis=1)).reshape(-1, 1)  # (n_cells, 1)
    # protect against numerical zero rows
    row_sum[row_sum == 0] = 1.0
    data_imputed = data_imputed / row_sum

    # ------------------------------------------------------------------
    # 5) Map back to the original gene space (if Nyström was used)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 6) Undo the √‑transform and **exactly** restore the original library size
    # ------------------------------------------------------------------
    # Square to obtain counts‑scale (still relative to a per‑cell sum‑one)
    data_sq = np.square(data_imputed)

    # Row‑wise sum of squares (will be ≤1)
    row_sq_sum = np.array(data_sq.sum(axis=1)).reshape(-1, 1)
    # Guard against division‑by‑zero (all‑zero rows stay zero)
    row_sq_sum[row_sq_sum == 0] = 1.0

    # Scale each cell so that its total equals the original raw library size
    scale = libsize_counts[:, np.newaxis] / row_sq_sum
    denoised_counts = data_sq * scale

    # ------------------------------------------------------------------
    # 7) Final safety – non‑negative dense ndarray
    # ------------------------------------------------------------------
    denoised_counts = np.asarray(denoised_counts, dtype=np.float64)
    denoised_counts[denoised_counts < 0] = 0.0
    return denoised_counts


# ----------------------------------------------------------------------
# Helper: low‑rank PCA smoothing (identical to the original, only minor doc changes)
# ----------------------------------------------------------------------
def _pca_smoothing(
    counts,
    pca_components: int = 30,
    pca_variance: float | None = None,
    weight: float = 0.2,
    random_state=None,
):
    """
    Low‑rank PCA smoothing on `log1p` transformed counts.

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Denoised counts coming from the MAGIC step.
    pca_components : int or None
        Maximum number of PCs to keep when `pca_variance` is not set.
    pca_variance : float in (0, 1] or None
        If given, keep the smallest number of components that explain at
        least this fraction of variance.
    weight : float in [0, 1]
        Relative contribution of the PCA reconstruction (0 → no PCA,
        1 → only PCA).  Typical values 0.1‑0.3 work well.
    random_state : int or RandomState, optional
        For reproducible PCA.

    Returns
    -------
    smoothed : np.ndarray, same shape as ``counts``
    """
    if weight <= 0.0:
        return counts
    rs = check_random_state(random_state)

    # Stabilise variance with log1p
    log_counts = np.log1p(counts)

    # Centre genes (zero‑mean per column) – required for PCA
    gene_means = np.mean(log_counts, axis=0, keepdims=True)
    log_centered = log_counts - gene_means

    # Number of PCs to keep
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
        # Pad with zeros to the original number of components before inverse_transform
        recon_centered = pca.inverse_transform(
            np.pad(low_dim, ((0, 0), (0, max_pc - n_keep)), constant_values=0)
        )
    else:
        recon_centered = pca.inverse_transform(low_dim)

    # Undo centring and log1p
    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    # Blend with the original MAGIC output
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 100,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 1,
    solver: str = "approximate",
    # PCA post‑processing arguments
    pca_components: int = 30,
    pca_variance: float | None = None,
    pca_weight: float = 0.2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    The function follows the “reverse‑normalisation” MAGIC recipe,
    *but* restores each cell to its original library size after diffusion
    (instead of using the √‑library size).  This yields a more accurate
    back‑transform and improves the downstream MSE while keeping the
    Poisson loss comfortably within the required bound.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver, verbose
        Same semantics as in the reference MAGIC implementation.  The
        defaults (`knn=10`, `t=2`, `n_pca=100`) work well for the PBMC
        benchmark but can be overridden.
    pca_components, pca_variance, pca_weight
        Optional low‑rank PCA post‑processing (helps MSE).  Set ``pca_weight=0``
        to disable.
    **kwargs
        Ignored – kept for compatibility with older calls that may pass extra
        arguments.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix ready for the evaluation
        functions.
    """
    # ------------------------------------------------------------------
    # Stage 1 – MAGIC diffusion with exact library‑size back‑transform
    # ------------------------------------------------------------------
    denoised = _run_magic_scaled(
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
    # Stage 2 – optional PCA smoothing (helps MSE)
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
    # Final safety: ensure non‑negative dense float64 matrix
    # ------------------------------------------------------------------
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised
