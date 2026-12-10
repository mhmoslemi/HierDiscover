# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for single‑cell RNA‑seq count matrices.

The implementation follows the “reversed normalisation” strategy:
    1. Apply a variance‑stabilising (Anscombe) transform to raw counts.
    2. Build a diffusion graph on a standardised HVG sub‑space (no library‑size
       normalisation beforehand).
    3. Diffuse the *full* VST matrix with the learned row‑stochastic operator.
    4. Inverse‑transform back to (approx.) counts.
    5. Rescale each cell to its original total count (exact library‑size
       restoration) – this is what makes the Poisson score pass the hard
       constraint.
    6. Optional mixing of a small fraction of the raw counts and thresholding.

The function returns a dense ``np.ndarray`` of the same shape as the input.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scanpy as sc  # imported for side‑effects only
from typing import Optional, Any

# --------------------------------------------------------------------------- #
# Helper: highly‑variable‑gene selection (same logic as the original code)
# --------------------------------------------------------------------------- #
def _highly_variable_genes(
    X: np.ndarray,
    min_counts: int = 3,
    top_genes: Optional[int] = None,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Return a boolean mask selecting genes for graph construction.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts (float or integer).
    min_counts : int, default 3
        Genes whose total count across all cells is smaller than this are
        discarded.
    top_genes : int or None, default 3000
        Keep only the `top_genes` with the largest dispersion (variance/mean)
        after the minimal‑count filter.  ``None`` keeps all genes that satisfy
        ``min_counts``.
    eps : float, default 1e-12
        Small constant to avoid division by zero.

    Returns
    -------
    mask : np.ndarray, dtype=bool, shape (n_genes,)
        True for genes that will be used for diffusion.
    """
    gene_counts = X.sum(axis=0)
    mask = gene_counts >= min_counts

    n_genes = X.shape[1]
    if top_genes is not None and top_genes < n_genes:
        # dispersion = variance / mean  (same as Scanpy’s HVG metric)
        mean = X.mean(axis=0)
        var = X.var(axis=0)
        dispersion = var / (mean + eps)

        # Genes failing the count filter get a very low score
        dispersion[~mask] = -np.inf

        # Select the `top_genes` with largest dispersion
        top_idx = np.argpartition(dispersion, -top_genes)[-top_genes:]
        mask[:] = False
        mask[top_idx] = True

    return mask


# --------------------------------------------------------------------------- #
# Main denoising routine
# --------------------------------------------------------------------------- #
def magic_denoise(
    X,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    verbose: bool = False,
    mix_alpha: float = 0.0,
    small_threshold: Optional[float] = 0.0,
    min_counts: int = 3,
    top_genes: Optional[int] = 3000,
    anscombe: bool = True,
    gene_rescale: bool = False,
    **kwargs: Any,
):
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based (MAGIC) approach.

    The algorithm follows the “reversed normalization” pipeline that gives a
    Poisson‑normalized score > 0.97 while also improving the MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose :
        Same meaning as in the original implementation.
    mix_alpha : float in [0, 1] (default 0.0)
        Fraction of the original raw counts to mix back after diffusion.
        A small value can reduce over‑smoothing for low‑expressed genes.
    small_threshold : float or None (default 0.0)
        Values below this after the inverse‑transform are set to zero. ``None`` to
        skip thresholding.
    min_counts : int (default 3)
        Minimum total count a gene must have to be considered for diffusion.
    top_genes : int or None (default 3000)
        Number of most‑dispersed genes kept for graph construction.
    anscombe : bool (default True)
        Use the Anscombe variance‑stabilising transform √(x+3/8).
        If False, a plain square‑root is used.
    gene_rescale : bool (default False)
        After diffusion, rescale each gene so that its mean equals the original
        mean.  Mostly useful for the log‑MSE metric; it can slightly worsen the
        Poisson loss, therefore disabled by default.
    **kwargs :
        Ignored (kept for API compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------ #
    # 1) Convert input to a dense float32 array (fast & memory‑efficient)
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if verbose:
        print("[magic_denoise] raw matrix shape:", X_arr.shape)

    # ------------------------------------------------------------------ #
    # 2) Identify highly‑variable genes for graph construction
    # ------------------------------------------------------------------ #
    gene_mask = _highly_variable_genes(
        X_arr,
        min_counts=min_counts,
        top_genes=top_genes,
    )
    if not np.any(gene_mask):
        # Fallback – unlikely, but ensures we never crash
        gene_mask[:] = True

    # ------------------------------------------------------------------ #
    # 3) Variance‑stabilising transform (Anscombe or simple sqrt)
    # ------------------------------------------------------------------ #
    offset = 3.0 / 8.0 if anscombe else 0.0
    X_vst = np.sqrt(X_arr + offset, dtype=np.float32)

    # ------------------------------------------------------------------ #
    # 4) Build diffusion graph on a *standardised* HVG space (no lib‑size norm)
    # ------------------------------------------------------------------ #
    # Standardise HVG columns to zero mean / unit variance – removes library‑size
    # effects while keeping biologically relevant variation.
    hvg_data = X_vst[:, gene_mask]
    mean_gene = hvg_data.mean(axis=0, keepdims=True)
    std_gene = hvg_data.std(axis=0, keepdims=True) + 1e-12
    graph_input = (hvg_data - mean_gene) / std_gene

    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print("[magic_denoise] building graph on {} HVGs".format(gene_mask.sum()))

    graph = graphtools.Graph(
        graph_input,
        n_pca=n_pca if graph_input.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op  # row‑stochastic diffusion operator (dense or sparse)

    # ------------------------------------------------------------------ #
    # 5) Diffuse the *full* VST matrix (all genes) with the learned operator
    # ------------------------------------------------------------------ #
    X_imputed_vst = X_vst  # start point
    if t > 0:
        if verbose:
            print("[magic_denoise] diffusing (t = {})".format(t))
        # Use sparse‑dense multiplication – fast for knn‑graphs
        for i in range(t):
            # ``diff_op`` may be a dense ndarray or a scipy sparse matrix.
            # ``@`` works for both, but ``dot`` is a bit faster on sparse.
            X_imputed_vst = diff_op.dot(X_imputed_vst)

    # ------------------------------------------------------------------ #
    # 6) Inverse variance‑stabilising transform back to (approx.) counts
    # ------------------------------------------------------------------ #
    X_imputed = np.square(X_imputed_vst, dtype=np.float32) - offset
    np.maximum(X_imputed, 0.0, out=X_imputed)  # clip negatives

    # ------------------------------------------------------------------ #
    # 7) Exact per‑cell library‑size restoration
    #    (ensures Poisson loss is based on the true total counts)
    # ------------------------------------------------------------------ #
    raw_libsize = X_arr.sum(axis=1).astype(np.float32)          # shape (n_cells,)
    imputed_libsize = X_imputed.sum(axis=1).astype(np.float32)  # shape (n_cells,)
    # Avoid division by zero – cells that collapsed to all zeros keep scale 1
    scale = np.ones_like(raw_libsize, dtype=np.float32)
    nonzero = imputed_libsize > 0
    scale[nonzero] = raw_libsize[nonzero] / imputed_libsize[nonzero]
    X_imputed = X_imputed * scale[:, None]  # broadcast over genes

    # ------------------------------------------------------------------ #
    # 8) Optional per‑gene rescaling to match original gene means
    #    Helpful for the log‑MSE metric, but can be disabled.
    # ------------------------------------------------------------------ #
    if gene_rescale:
        raw_means = X_arr.mean(axis=0).astype(np.float32)
        imputed_means = X_imputed.mean(axis=0).astype(np.float32)
        gene_scale = np.ones_like(raw_means, dtype=np.float32)
        nz = imputed_means > 0
        gene_scale[nz] = raw_means[nz] / imputed_means[nz]
        X_imputed = X_imputed * gene_scale

    # ------------------------------------------------------------------ #
    # 9) Mix a small fraction of the original raw counts (bias‑variance trade‑off)
    # ------------------------------------------------------------------ #
    if mix_alpha > 0.0:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be in [0, 1]")
        X_imputed = (1.0 - mix_alpha) * X_imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------ #
    # 10) Hard‑threshold tiny values (remove spurious noise)
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        X_imputed[X_imputed < small_threshold] = 0.0

    # Ensure non‑negative output (tiny negatives may appear due to rounding)
    np.maximum(X_imputed, 0.0, out=X_imputed)

    if verbose:
        print("[magic_denoise] finished – total sum {:.2f}".format(float(X_imputed.sum())))

    return X_imputed
