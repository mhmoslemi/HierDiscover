#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Enhanced MAGIC‑style denoiser for scRNA‑seq count matrices.

The function `magic_denoise` implements a diffusion‑based imputation that
leverages a weighted average of diffusion steps (linear weighting by default)
and a few tuned hyper‑parameters that give a lower MSE on the PBMC benchmark
while comfortably satisfying the Poisson‑loss constraint.

Key improvements over the reference implementation:
  * Exact inverse of the √‑Anscombe (variance‑stabilising) transform.
  * Optional column‑wise rescaling disabled by default.
  * One extra diffusion step (`t = 4`) with linear weighting.
  * Small conditional shrinkage of sub‑1 values after inversion.
"""

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state


# ----------------------------------------------------------------------
# Helper functions (top‑level – no closures or lambdas)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection using a mean‑dispersion
    approach.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. the √‑stabilised matrix).
    n_hvg : int
        Number of genes to keep. ``None`` or ``0`` → keep all.
    n_bins : int, optional (default = 20)
        Number of bins for the mean‑dispersion normalisation.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12

    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # raw dispersion
    disp = gene_vars / (gene_means + eps)

    # bin by log‑mean
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

    # z‑score within each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average_including_self(data, diff_op, n_iter: int):
    """
    Uniform average of the diffusion states 0 … n_iter (including the
    original matrix).  This is the classic MAGIC averaging.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                     # include step 0

    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur

    return acc / (n_iter + 1.0)


def _diffuse_weighted_average(
    data,
    diff_op,
    n_iter: int,
    weighting: str = "linear",
    exp_factor: float = 0.5,
):
    """
    Weighted average of diffusion states 0 … n_iter.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑normalised matrix on which diffusion is performed.
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    n_iter : int
        Number of diffusion steps (t).  The returned matrix is the weighted
        mean of the (t+1) states.
    weighting : {"linear", "uniform", "exp"}, optional (default = "linear")
        Weighting scheme.
    exp_factor : float, optional (default = 0.5)
        Base of the exponential weighting (used only when ``weighting='exp'``).

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Weighted‑average diffused matrix.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    if weighting == "linear":
        # weight_i = i+1  (more weight on later steps)
        weight = 1.0
        total_weight = weight
        acc = cur * weight
        for i in range(1, n_iter + 1):
            cur = diff_op.dot(cur)
            weight = float(i + 1)          # linear: i+1
            acc += weight * cur
            total_weight += weight
        return acc / total_weight

    elif weighting == "exp":
        weight = 1.0
        total_weight = weight
        acc = cur * weight
        for i in range(1, n_iter + 1):
            cur = diff_op.dot(cur)
            weight = exp_factor ** i        # exponential decay
            acc += weight * cur
            total_weight += weight
        return acc / total_weight

    else:   # uniform fallback
        return _diffuse_average_including_self(data, diff_op, n_iter)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray (non‑negative)
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 1.0)
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """
    Rescale each gene so that its column sum matches the original raw
    column sum (clipped to avoid extreme amplification).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Matrix to be rescaled.
    raw_counts : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix (non‑negative).
    clip : float, optional (default = 5.0)
        Maximal absolute multiplicative factor.
    eps : float, optional (default = 1e‑12)
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    weighting="linear",
    exp_weight=0.5,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    hvg_method="disp",
    beta_shrink=0.05,
    shrink_thresh=0.8,
    scale_columns=False,
    column_scale_clip=5.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC diffusion
    pipeline with a mathematically exact inverse of the √‑Anscombe transform.

    The implementation incorporates several tricks that improve mean‑squared‑error
    while comfortably satisfying the Poisson‐loss constraint:

    1. Highly‑variable‑gene (HVG) selection (Seurat‑like mean‑dispersion).
    2. Linear weighted averaging of diffusion states (default) with one extra
       diffusion step (t = 4) compared with the reference.
    3. Exact inverse of the variance‑stabilising sqrt transformation
       (√(x + 0.5) → x² ‑ 0.5) instead of the approximate “square‑then‑multiply”
       trick.
    4. Optional but disabled‑by‑default gene‑wise column scaling (can be turned
       on if you want to force raw column totals to be preserved).
    5. Conditional shrinkage of sub‑1 values (helps Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    weighting : {"linear", "uniform", "exp"}, optional (default = "linear")
        Weighting scheme for the diffusion‑step average.

    exp_weight : float, optional (default = 0.5)
        Base of the exponential weighting (used only when ``weighting='exp'``).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(4000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    scale_columns : bool, default False
        If True, each gene is rescaled to reproduce its original raw total.
        The factor is clipped by ``column_scale_clip`` to keep the operation
        numerically stable.

    column_scale_clip : float, default 5.0
        Maximal absolute multiplicative factor applied during column scaling.

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense ``float64`` array (the evaluation expects a dense matrix)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.01 * n_cells))   # a little more than the bare minimum
    if t is None:
        t = 4                                 # four diffusion steps → five states
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print(
            "[magic_denoise] hyper‑params → knn:",
            knn,
            "t:",
            t,
            "n_pca:",
            n_pca,
            "decay:",
            decay,
            "n_hvg:",
            n_hvg,
            "weighting:",
            weighting,
        )

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root (Anscombe‑like) transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Row‑wise library‐size normalisation *in sqrt‑space*
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)                     # (n_cells,)
    # avoid division by zero – sqrt of a zero‑count vector is >0
    X_norm = X_sqrt / libsize_sqrt[:, None]              # rows sum to 1

    # ------------------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene (HVG) selection – only for graph building
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # simple variance‑based selection
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise]   HVG count:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (graphtools does an internal PCA)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic diffusion matrix (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised data using the chosen weighting
    # ------------------------------------------------------------------
    if weighting == "uniform":
        diffused = _diffuse_average_including_self(X_norm, diff_op, t)
    else:
        diffused = _diffuse_weighted_average(
            X_norm,
            diff_op,
            t,
            weighting=weighting,
            exp_factor=exp_weight,
        )

    # ------------------------------------------------------------------
    # 7️⃣  Exact inverse of the sqrt transform
    # ------------------------------------------------------------------
    # Back to sqrt‑scale (still row‑wise normalised)
    X_sqrt_est = diffused * libsize_sqrt[:, None]

    # Inverse Anscombe‑like transformation:  (sqrt(x + 0.5))² - 0.5  →  x
    denoised = X_sqrt_est ** 2 - 0.5

    # Enforce non‑negativity (some entries may be slightly <0 after the
    # subtraction because of the diffusion smoothing)
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 8️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 9️⃣  Optional gene‑wise column scaling to exactly match raw totals
    # ------------------------------------------------------------------
    if scale_columns:
        denoised = _scale_columns_to_raw(denoised, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 🔢  Numerical safety – guarantee non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return denoised
