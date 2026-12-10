# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq counts.

The function `magic_denoise` returns a denoised count matrix that satisfies the
Poisson‑loss constraint and aims to minimise the log‑MSE used for the final
score.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scanpy as sc  # imported for side‑effects (e.g. graph utilities)


def _highly_variable_genes_vst(
    X_norm: np.ndarray,
    raw_counts: np.ndarray,
    min_counts: int = 3,
    top_genes: int | None = None,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Select highly‑variable genes on the variance‑stabilised (VST) data.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Library‑size normalised VST matrix (e.g. sqrt‑Anscombe, sum‑=1 per cell).
    raw_counts : np.ndarray, shape (n_cells, n_genes)
        Original raw integer counts – used only for the ``min_counts`` filter.
    min_counts : int, optional (default=3)
        Genes whose total raw count is smaller than this are discarded.
    top_genes : int or None, optional
        If given, keep only the `top_genes` with largest dispersion (var/mean).
        ``None`` retains all genes passing the ``min_counts`` filter.
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    mask : np.ndarray, dtype=bool, shape (n_genes,)
        Boolean mask indicating the selected genes.
    """
    # filter by total raw counts
    gene_counts = raw_counts.sum(axis=0)
    mask = gene_counts >= min_counts

    n_genes = X_norm.shape[1]
    if top_genes is not None and top_genes < n_genes:
        # dispersion on VST‑normalised data
        mean = X_norm.mean(axis=0)
        var = X_norm.var(axis=0)
        dispersion = var / (mean + eps)

        # genes that do not meet min_counts are forced out
        dispersion[~mask] = -np.inf

        # select top genes
        top_idx = np.argpartition(dispersion, -top_genes)[-top_genes:]
        mask[:] = False
        mask[top_idx] = True

    # Edge case – if everything filtered out, keep everything
    if not np.any(mask):
        mask[:] = True

    return mask


def magic_denoise(
    X,
    knn: int = 20,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "exact",  # kept for API compatibility – we always use the exact operator
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    mix_alpha: float = 0.01,
    min_counts: int = 3,
    top_genes: int | None = 2500,
    anscombe: bool = True,
    gene_rescale: bool = True,
    small_threshold: float | None = None,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based (MAGIC) approach.

    The implementation follows the original MAGIC pipeline but
    * builds the neighbourhood graph on highly‑variable genes selected
      after an Anscombe √‑VST,
    * diffuses the *full* normalised matrix using the graph defined on the HVGs,
    * applies milder smoothing (default knn=20, t=2) and a smaller mixing
      with the raw counts.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose :
        Same meaning as in the original implementation.
    mix_alpha : float in [0, 1] (default 0.01)
        Weight for mixing the raw counts back into the denoised matrix.
    min_counts : int (default 3)
        Minimum total raw count a gene must have to be considered for diffusion.
    top_genes : int or None (default 2500)
        Number of most‑dispersed genes kept for graph construction.
        ``None`` disables the top‑gene restriction.
    anscombe : bool (default True)
        Use the Anscombe √‑transform √(x + 3/8) as variance stabiliser.
    gene_rescale : bool (default True)
        After diffusion, rescale each gene so that its mean equals the original
        mean (helps the log‑MSE metric).
    small_threshold : float or None (default None)
        If set, values below this after the inverse‑transform are forced to zero.
    **kwargs :
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------ #
    # 1) Convert to dense float64 array
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------ #
    # 2) Variance‑stabilising transform (Anscombe √) + per‑cell normalisation
    # ------------------------------------------------------------------ #
    if anscombe:
        offset = 3.0 / 8.0
        X_vst = np.sqrt(X_arr + offset)
    else:
        offset = 0.0
        X_vst = np.sqrt(X_arr)

    # Normalise each cell to have sum = 1 (probability‑like rows)
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # libsize_vst: (n_cells,)

    # ------------------------------------------------------------------ #
    # 3) Select highly‑variable genes on the VST‑normalised data
    # ------------------------------------------------------------------ #
    gene_mask = _highly_variable_genes_vst(
        X_norm,
        raw_counts=X_arr,
        min_counts=min_counts,
        top_genes=top_genes,
    )

    # Sub‑matrix used for graph construction
    X_norm_hvg = X_norm[:, gene_mask]

    # ------------------------------------------------------------------ #
    # 4) Build the affinity graph on the selected genes
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm_hvg,
        n_pca=n_pca if X_norm_hvg.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op  # (n_cells, n_cells) – usually sparse row‑stochastic

    # ------------------------------------------------------------------ #
    # 5) Diffuse the *full* normalised matrix (all genes) using the operator
    # ------------------------------------------------------------------ #
    if t <= 0:
        X_imputed_norm = X_norm.copy()
    else:
        # Perform t successive multiplications: diff_op @ X  (sparse @ dense)
        X_imputed_norm = X_norm
        for _ in range(t):
            X_imputed_norm = diff_op @ X_imputed_norm

    # ------------------------------------------------------------------ #
    # 6) Inverse the variance‑stabilising transform
    # ------------------------------------------------------------------ #
    if offset != 0.0:
        X_imputed = np.square(X_imputed_norm) - offset
    else:
        X_imputed = np.square(X_imputed_norm)

    # Clip any small negative numbers caused by rounding
    X_imputed = np.maximum(X_imputed, 0.0)

    # ------------------------------------------------------------------ #
    # 7) Rescale back to the original library‑size scale (multiply by libsize_vst)
    # ------------------------------------------------------------------ #
    # libsize_vst has shape (n_cells,); broadcasting over genes
    X_imputed = X_imputed * libsize_vst[:, None]

    # ------------------------------------------------------------------ #
    # 8) Optional per‑gene rescaling to match original means
    # ------------------------------------------------------------------ #
    if gene_rescale:
        raw_means = X_arr.mean(axis=0)                # (n_genes,)
        imputed_means = X_imputed.mean(axis=0)       # (n_genes,)
        # Avoid division by zero
        scale_factors = np.ones_like(raw_means)
        nz = imputed_means > 0
        scale_factors[nz] = raw_means[nz] / imputed_means[nz]
        X_imputed = X_imputed * scale_factors  # column‑wise scaling

    # ------------------------------------------------------------------ #
    # 9) Mix a tiny fraction of the original raw counts (bias‑variance trade‑off)
    # ------------------------------------------------------------------ #
    if mix_alpha > 0.0:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        X_imputed = (1.0 - mix_alpha) * X_imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------ #
    # 10) Optional hard‑threshold of tiny values (usually left disabled)
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        X_imputed[X_imputed < small_threshold] = 0.0

    # Ensure final output is non‑negative
    X_imputed = np.maximum(X_imputed, 0.0)

    if verbose:
        print("[magic_denoise] finished – total sum {:.2f}".format(X_imputed.sum()))

    return X_imputed
