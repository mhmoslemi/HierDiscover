# -*- coding: utf-8 -*-

"""Improved MAGIC denoiser for scRNA‑seq count matrices.

The implementation stays within the allowed libraries (numpy, scipy, sklearn,
graphtools, scprep, scanpy) and returns a dense ``np.ndarray`` of the same
shape as the input raw count matrix.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state


# ----------------------------------------------------------------------
# Helper: highly‑variable‑gene selection (simple dispersion based)
# ----------------------------------------------------------------------
def _select_hvg_indices(X_norm: np.ndarray, n_top: int | None) -> np.ndarray | None:
    """
    Return column indices of the ``n_top`` most variable genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Library‑size normalised (rows sum to 1) data on which dispersion is
        computed.
    n_top : int or None
        Number of genes to keep.  ``None`` or a value larger than the total
        number of genes returns ``None`` (i.e. use all genes).

    Returns
    -------
    idx : np.ndarray or None
        1‑D array of selected column indices, or ``None`` if no selection is
        required.
    """
    if n_top is None:
        return None
    n_genes = X_norm.shape[1]
    if n_top >= n_genes:
        return None

    # simple dispersion = variance / (mean + eps)
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0, ddof=1)
    dispersion = gene_vars / (gene_means + 1e-8)

    # take the highest‑dispersion genes
    idx = np.argsort(dispersion)[::-1][:n_top]
    return idx


# ----------------------------------------------------------------------
# Core MAGIC diffusion (with HVG graph)
# ----------------------------------------------------------------------
def _run_magic_hvg(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    n_hvgs: int | None = 2000,
    verbose: bool = False,
) -> np.ndarray:
    """
    Perform the reverse‑normalisation MAGIC diffusion using a graph built on
    highly‑variable genes.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.
    n_hvgs : int or None, default 2000
        Number of highly‑variable genes used for graph construction.  ``None``
        disables the selection and uses all genes.

    Returns
    -------
    denoised_counts : np.ndarray, shape (n_cells, n_genes)
        Denoised (still in the original count scale, but not integer‑rounded).
    """
    # ------------------------------------------------------------------
    # 1) √‑transform and library‑size normalisation (the “reverse” order!)
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X)

    # row‑sum = 1, keep the original √‑library size for back‑transform
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )  # X_norm.shape == X.shape, rows sum to 1

    # ------------------------------------------------------------------
    # 2) (optional) highly‑variable‑gene selection for the graph
    # ------------------------------------------------------------------
    hvg_idx = _select_hvg_indices(X_norm, n_hvgs)
    if hvg_idx is None:
        X_graph = X_norm
    else:
        X_graph = X_norm[:, hvg_idx]

    # ------------------------------------------------------------------
    # 3) Build the k‑NN graph (graphtools does an internal PCA)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Markov diffusion operator – a sparse (n_cells × n_cells) matrix
    diff_op = graph.diff_op

    # ------------------------------------------------------------------
    # 4) Diffuse *the full* normalised matrix (all genes) for `t` steps
    # ------------------------------------------------------------------
    data_imputed = X_norm
    for _ in range(t):
        # sparse @ dense → dense; still cheap because diff_op is very sparse
        data_imputed = diff_op.dot(data_imputed)

    # ------------------------------------------------------------------
    # 5) Back‑transform to the original count space
    # ------------------------------------------------------------------
    data_imputed = np.square(data_imputed)  # undo √‑transform
    # multiply each row by the stored √‑library size
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    # guarantee a dense, non‑negative array
    denoised_counts = np.asarray(data_imputed, dtype=np.float64)
    denoised_counts[denoised_counts < 0] = 0.0
    return denoised_counts


# ----------------------------------------------------------------------
# Helper: scaled PCA smoothing (log1p → z‑score → PCA → reconstruct)
# ----------------------------------------------------------------------
def _pca_smoothing_scaled(
    counts: np.ndarray,
    pca_components: int = 30,
    pca_variance: float | None = None,
    weight: float = 0.3,
    random_state: int | np.random.RandomState | None = None,
) -> np.ndarray:
    """
    Low‑rank PCA smoothing that first z‑scores the log‑transformed data.
    The reconstruction is blended with the original counts.

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (typically the output of the MAGIC step).
    pca_components : int, optional (default 30)
        Upper bound on the number of PCs to retain when ``pca_variance`` is not
        given.
    pca_variance : float in (0, 1] or None
        If set, keep the smallest number of PCs that explain at least this
        fraction of variance.
    weight : float in [0, 1]
        Contribution of the PCA reconstruction (the rest stays the MAGIC output).
    random_state : int or RandomState, optional
        For reproducible PCA.

    Returns
    -------
    smoothed : np.ndarray, same shape as ``counts``
        The result after PCA‑based low‑rank smoothing.
    """
    if weight <= 0.0:
        return counts

    rs = check_random_state(random_state)

    # ------------------------------------------------------------------
    # Log‑stabilise and then z‑standardise gene‑wise
    # ------------------------------------------------------------------
    log_counts = np.log1p(counts)

    gene_means = np.mean(log_counts, axis=0, keepdims=True)
    gene_stds = np.std(log_counts, axis=0, keepdims=True) + 1e-8

    log_centered_std = (log_counts - gene_means) / gene_stds

    # ------------------------------------------------------------------
    # PCA on the standardized matrix
    # ------------------------------------------------------------------
    max_pc = (
        min(pca_components, log_centered_std.shape[1])
        if pca_components is not None
        else log_centered_std.shape[1]
    )
    pca = PCA(
        n_components=max_pc,
        svd_solver="randomized",
        random_state=rs,
    )
    low_dim = pca.fit_transform(log_centered_std)

    if pca_variance is not None:
        # keep only as many components as needed for the requested variance
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_keep = int(np.searchsorted(cumvar, pca_variance) + 1)
        low_dim = low_dim[:, :n_keep]

        # Pad the low‑dim representation so that `inverse_transform` works
        padded = np.zeros((low_dim.shape[0], max_pc), dtype=low_dim.dtype)
        padded[:, :n_keep] = low_dim
        recon_centered_std = pca.inverse_transform(padded)
    else:
        recon_centered_std = pca.inverse_transform(low_dim)

    # ------------------------------------------------------------------
    # Undo the gene‑wise standardisation
    # ------------------------------------------------------------------
    recon_centered = recon_centered_std * gene_stds
    recon_log = recon_centered + gene_means

    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    # ------------------------------------------------------------------
    # Blend MAGIC output with the PCA reconstruction
    # ------------------------------------------------------------------
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


# ----------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    # ------------------------------------------------------------------
    # PCA post‑processing parameters
    # ------------------------------------------------------------------
    pca_components: int = 30,
    pca_variance: float | None = None,
    pca_weight: float = 0.3,
    # ------------------------------------------------------------------
    # HVG selection parameters
    # ------------------------------------------------------------------
    hvgs_n_top: int | None = 2000,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix.

    This implementation builds the diffusion operator on a compact set of
    highly‑variable genes, performs exact diffusion, and finally applies a
    variance‑stabilised PCA smoothing step.  It returns a dense ``np.ndarray``
    with the same shape as the input.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose
        Core MAGIC hyper‑parameters (see original implementation).
    pca_components, pca_variance, pca_weight
        Parameters that control the optional low‑rank PCA smoothing step.
    hvgs_n_top
        Number of highly‑variable genes used for graph construction.  ``None``
        disables the selection and uses all genes.
    **kwargs
        Ignored – present for backward compatibility with older calls.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the evaluation functions.
    """
    # ------------------------------------------------------------------
    # Stage 1 – MAGIC diffusion with HVG‑based graph (exact diffusion)
    # ------------------------------------------------------------------
    denoised = _run_magic_hvg(
        X,
        knn=knn,
        t=t,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        n_hvgs=hvgs_n_top,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # Stage 2 – optional scaled PCA smoothing (helps the MSE)
    # ------------------------------------------------------------------
    if pca_weight > 0.0:
        denoised = _pca_smoothing_scaled(
            denoised,
            pca_components=pca_components,
            pca_variance=pca_variance,
            weight=pca_weight,
            random_state=random_state,
        )

    # final safety: non‑negative, double‑precision ndarray
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised
