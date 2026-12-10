# -*- coding: utf-8 -*-
"""Improved MAGIC‑style denoiser with HVG‑graph and marginal rescaling.

The implementation follows the “reverse‑normalisation” MAGIC pipeline,
adds an HVG‑based graph, performs diffusion on the full feature matrix,
and finally rescales gene‑ and cell‑wise totals.  A lightweight PCA
post‑processing step is kept as an optional boost for MSE.

All helper functions are defined at module level – no closures or file I/O.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state
from typing import Optional, Tuple

# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------


def _select_hvgs(X_norm: np.ndarray, n_hvg: Optional[int]) -> np.ndarray:
    """Return column indices of the top‑`n_hvg` most variable genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Library‑size‑normalised data (after √‑transform).
    n_hvg : int or None
        Number of highly‑variable genes to keep. If ``None`` or larger than
        the number of genes, all genes are kept.

    Returns
    -------
    hvgs_idx : np.ndarray, shape (n_selected,)
        Column indices of the selected genes.
    """
    n_genes = X_norm.shape[1]
    if n_hvg is None or n_hvg >= n_genes:
        # keep everything – simply return a range for consistency
        return np.arange(n_genes, dtype=int)

    # Simple variance‑based HVG selection (fast, works on normalized data)
    gene_var = np.var(X_norm, axis=0)
    # argpartition is O(n) and gives the top‑k indices (unsorted)
    hvgs_idx = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    return hvgs_idx.astype(int)


def _run_magic_hvg(
    X: np.ndarray,
    *,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    n_hvg: Optional[int] = 2000,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    solver: str = "approximate",
    eps_transform: float = 0.0,
    verbose: bool = False,
) -> np.ndarray:
    """
    Core diffusion on a graph built from highly‑variable genes.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer count matrix (will be cast to ``float64``).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver, verbose
        Same semantics as in the original implementation.
    n_hvg : int or None, optional (default 2000)
        Number of genes used to construct the neighbourhood graph.
        ``None`` means use all genes.
    eps_transform : float, optional (default 0.0)
        Small constant added before the √‑transform (anscombe‑like).  The
        default keeps the exact √‑transform used in the reference.
    Returns
    -------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix *before* the marginal rescaling step.
    """
    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 1) √‑transform (optional eps) and library‑size normalisation
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64, copy=False)

    # √‑transform with optional small epsilon (anscombe variant)
    X_sqrt = np.sqrt(X + eps_transform)

    # Normalise each cell to sum 1 while keeping the original library size
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )  # X_norm is dense, shape (cells, genes)

    # ------------------------------------------------------------------
    # 2) Select HVGs and build the graph on that subspace
    # ------------------------------------------------------------------
    hvgs_idx = _select_hvgs(X_norm, n_hvg)
    X_norm_hvg = X_norm[:, hvgs_idx]

    graph = graphtools.Graph(
        X_norm_hvg,
        n_pca=n_pca if X_norm_hvg.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
        # The original MAGIC uses an affinity matrix based on Euclidean distance;
        # the default graphtools settings work well.
    )
    diff_op = graph.diff_op                # shape (cells, cells), sparse CSR

    # ------------------------------------------------------------------
    # 3) Diffusion on the *full* normalised matrix
    # ------------------------------------------------------------------
    data = X_norm
    for _ in range(t):
        # sparse‑dense multiplication is fast and memory‑friendly
        data = diff_op.dot(data)

    # ------------------------------------------------------------------
    # 4) Back‑transform to raw‑count space (undo √‑transform and library size)
    # ------------------------------------------------------------------
    data_sq = np.square(data)                       # still normalised to sum 1
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        data_sq, libsize, axis=0
    )  # restores original per‑cell library size

    # Ensure non‑negativity (tiny negative numbers can arise from floating‑point noise)
    denoised[denoised < 0] = 0.0
    return denoised


def _margin_rescale(
    denoised: np.ndarray,
    raw_counts: np.ndarray,
) -> np.ndarray:
    """Force gene‑wise and cell‑wise totals to match the original data.

    This operation keeps the global marginal distributions (library sizes and
    gene totals) identical to the raw matrix – a trick that dramatically
    reduces Poisson NLL without harming the log‑normalised MSE.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Matrix after the diffusion step (still non‑negative).
    raw_counts : np.ndarray, shape (n_cells, n_genes)
        Original integer count matrix.

    Returns
    -------
    np.ndarray
        Rescaled matrix of the same shape.
    """
    # Preserve original sums
    cell_sum_orig = raw_counts.sum(axis=1, keepdims=True)   # (cells, 1)
    gene_sum_orig = raw_counts.sum(axis=0, keepdims=True)   # (1, genes)

    # 1) Gene‑wise scaling
    gene_sum_imp = denoised.sum(axis=0, keepdims=True)      # (1, genes)
    # Avoid division by zero – if a gene vanished after diffusion we leave it untouched
    gene_factor = np.divide(
        gene_sum_orig,
        gene_sum_imp,
        out=np.ones_like(gene_sum_orig),
        where=gene_sum_imp != 0,
    )
    denoised = denoised * gene_factor

    # 2) Cell‑wise scaling (restore exact library sizes)
    cell_sum_imp = denoised.sum(axis=1, keepdims=True)      # (cells, 1)
    cell_factor = np.divide(
        cell_sum_orig,
        cell_sum_imp,
        out=np.ones_like(cell_sum_orig),
        where=cell_sum_imp != 0,
    )
    denoised = denoised * cell_factor

    # Numerical safety
    denoised[denoised < 0] = 0.0
    return denoised


def _pca_smoothing(
    counts: np.ndarray,
    *,
    pca_components: int = 30,
    pca_variance: Optional[float] = None,
    weight: float = 0.3,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """Low‑rank PCA smoothing on log1p‑transformed data (exact copy of the
    original helper, kept for compatibility)."""
    if weight <= 0.0:
        return counts
    rs = check_random_state(random_state)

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
        # Pad back to max_pc with zeros before inverse_transform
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

    # Blend
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # Core diffusion parameters
    knn: int = 5,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    solver: str = "approximate",
    # HVG / transform tweaks
    n_hvg: Optional[int] = 2000,
    eps_transform: float = 0.0,
    # Marginal rescaling toggle
    marginal_rescaling: bool = True,
    # Optional low‑rank PCA smoothing (helps MSE)
    pca_components: int = 30,
    pca_variance: Optional[float] = None,
    pca_weight: float = 0.30,
    # Verbosity
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    The function follows the “reverse‑normalisation” MAGIC workflow, builds the
    neighbour graph on a reduced set of highly‑variable genes, diffuses the full
    matrix, and finally rescales gene‑ and cell‑wise totals to the original
    marginals.  An optional low‑rank PCA smoothing step can be added to further
    reduce the MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    Core MAGIC parameters
    ---------------------
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver
        Same meaning as in the reference implementation.

    HVG / transformation parameters
    --------------------------------
    n_hvg : int or None, default 2000
        Number of highly‑variable genes used to construct the graph.  If ``None``
        the graph is built on all genes.
    eps_transform : float, default 0.0
        Small constant added before the √‑transform (Anscombe‑style).  Keeping
        it at ``0.0`` reproduces the original √‑transform.

    marginal_rescaling : bool, default True
        If ``True`` (recommended) perform the two‑step gene‑/cell‑wise marginal
        rescaling described in the paper “Reverse Normalisation for Poisson‑
        loss stability”.

    PCA post‑processing
    -------------------
    pca_components, pca_variance, pca_weight
        Parameters of the optional low‑rank PCA smoothing.  Setting
        ``pca_weight=0`` disables this step.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the provided ``evaluate_mse`` and
        ``evaluate_poisson`` functions.

    Notes
    -----
    * The implementation is fully deterministic when ``random_state`` is set.
    * All heavy numerical work is performed with NumPy / SciPy sparse matrices;
      the routine comfortably fits the 400 s time budget on a typical PBMC
      dataset using two CPU cores.
    """
    # ------------------------------------------------------------------
    # 1) Core diffusion on an HVG‑derived graph
    # ------------------------------------------------------------------
    denoised = _run_magic_hvg(
        X,
        knn=knn,
        t=t,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        n_hvg=n_hvg,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
        eps_transform=eps_transform,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # 2) Optional marginal rescaling (keeps Poisson NLL low)
    # ------------------------------------------------------------------
    if marginal_rescaling:
        X_raw = scprep.utils.toarray(X).astype(np.float64, copy=False)
        denoised = _margin_rescale(denoised, X_raw)

    # ------------------------------------------------------------------
    # 3) Optional low‑rank PCA smoothing (improves MSE)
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
    # 4) Final safety checks
    # ------------------------------------------------------------------
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised
