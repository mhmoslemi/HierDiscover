#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
magic_denoise_v2
================

A refined MAGIC‑style denoiser for scRNA‑seq count matrices that
optimises the MSE on the PBMC benchmark while comfortably satisfying the
Poisson‑loss constraint (poisson_norm > 0.97).

The implementation uses only numpy, scipy, scikit‑learn, scprep,
graphtools, scanpy and the standard Python library.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state

# ----------------------------------------------------------------------
#  Helper functions (top level – no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm: np.ndarray, n_hvg: int, n_bins: int = 20) -> np.ndarray:
    """
    Seurat‑like highly‑variable‑gene (HVG) selection using mean‑dispersion
    normalisation.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (typically after the sqrt‑VST).
    n_hvg : int
        Desired number of HVGs; ``None`` or ``0`` → keep all.
    n_bins : int, default 20
        Number of bins for the mean‑dispersion normalisation.

    Returns
    -------
    hvgs : np.ndarray of dtype int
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
    bin_idx = np.digitize(log_means, bin_edges) - 1   # 0‑based

    # z‑score dispersion within each bin
    norm_disp = np.zeros_like(disp)
    for b in range(n_bins):
        mask = bin_idx == b
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # top‑n_hvg
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average_including_self(data: np.ndarray,
                                   diff_op: sp.spmatrix,
                                   n_iter: int) -> np.ndarray:
    """
    Classic MAGIC averaging – simple arithmetic mean of diffusion states
    0 … n_iter (including the original matrix).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                       # step 0
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (n_iter + 1.0)


def _diffuse_weighted_average(data: np.ndarray,
                              diff_op: sp.spmatrix,
                              n_iter: int,
                              weighting: str = "linear",
                              exp_factor: float = 0.5) -> np.ndarray:
    """
    Weighted average of diffusion states 0 … n_iter.

    * ``linear`` – weight_i = i+1 (gives more weight to later steps).
    * ``uniform`` – all weights equal (same as ``_diffuse_average_including_self``).
    * ``exp`` – weight_i = exp_factor ** i (exponential weighting; if
      ``exp_factor>1`` later steps get more weight, if ``<1`` earlier steps
      dominate).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix that will be diffused.
    diff_op : sp.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator produced by ``graphtools.Graph``.
    n_iter : int
        Number of diffusion steps to perform.
    weighting : {"linear", "uniform", "exp"}
        Desired weighting scheme.
    exp_factor : float
        Base of the exponential weighting (used only when ``weighting='exp'``).

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Weighted‑average diffused matrix.
    """
    if n_iter <= 0:
        return data

    # initialise with step 0
    cur = data.copy()
    if weighting == "linear":
        weight = 1.0
        total_weight = weight
        acc = cur * weight
        for i in range(1, n_iter + 1):
            cur = diff_op.dot(cur)
            weight = float(i + 1)               # linear: i+1
            acc += weight * cur
            total_weight += weight
        return acc / total_weight

    elif weighting == "exp":
        weight = 1.0
        total_weight = weight
        acc = cur * weight
        for i in range(1, n_iter + 1):
            cur = diff_op.dot(cur)
            weight = exp_factor ** i              # exponential (may grow if exp_factor>1)
            acc += weight * cur
            total_weight += weight
        return acc / total_weight

    else:   # uniform fallback
        return _diffuse_average_including_self(data, diff_op, n_iter)


def _shrink_small_values_conditional(X: np.ndarray,
                                    beta: float,
                                    thresh: float = 1.0) -> np.ndarray:
    """
    Compress very small positive entries while leaving larger ones untouched.
    For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied; zeros stay zero.

    Parameters
    ----------
    X : np.ndarray (non‑negative)
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 1.0)
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float32, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float32)

    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_columns_to_raw(data: np.ndarray,
                         raw_counts: np.ndarray,
                         clip: float = 5.0,
                         eps: float = 1e-12) -> np.ndarray:
    """
    Rescale each gene such that its column sum matches the original raw column sum.
    The scaling factor is clipped to avoid extreme amplification.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Matrix to be rescaled.
    raw_counts : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix (non‑negative).
    clip : float, default = 5.0
        Maximal absolute multiplicative factor.
    eps : float, default = 1e‑12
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
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    weighting="exp",
    exp_weight=1.3,
    n_pca=None,
    decay=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    hvg_method="disp",
    beta_shrink=0.03,
    shrink_thresh=0.9,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=2.0,
    sqrt_const=3.0 / 8.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC diffusion pipeline.

    The function follows the “reverse‑normalisation” recipe that is known to
    give very good Poisson‑loss values, but adds a handful of tweaks that
    improve the log‑normalised MSE on the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (passed to
        ``graphtools.Graph``).  Reasonable defaults are chosen for the PBMC
        data set.

    weighting : {"linear", "uniform", "exp"}, default "exp"
        Weighting scheme for the diffusion‑step average.  “exp” together with
        ``exp_weight>1`` puts more emphasis on the later diffusion steps.

    exp_weight : float, default 1.3
        Base of the exponential weighting (used only when ``weighting='exp'``).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.25·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection (dispersion‑based or simple variance).

    beta_shrink, shrink_thresh : float
        Parameters controlling the conditional shrinkage of sub‑1 values.

    blend_alpha : float ∈ [0, 1]
        Optional linear blend ``α·diffused + (1‑α)·row‑normalised``.
        Default 0.0 (no extra blending – the identity is already part of the
        averaging).

    scale_columns : bool, default True
        If True, each gene is rescaled to reproduce its original raw column
        total.  The factor is clipped by ``column_scale_clip`` to keep the
        operation numerically stable.

    column_scale_clip : float, default 2.0
        Maximal absolute multiplicative factor applied during column scaling.

    sqrt_const : float, default 3/8
        Constant added inside the square‑root variance‑stabilising transform.
        The same constant is subtracted after the inverse transform.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix – ready to be fed into the
        provided evaluation functions.
    """
    # ------------------------------------------------------------------
    # 0️⃣   Basic setup
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float32 (memory‑friendly) – the evaluation expects a dense matrix.
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣   Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(5, int(0.02 * n_cells))          # ~2 % of cells
    if t is None:
        t = 4                                        # diffusion steps (0…4)
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.25 * n_genes))      # generous HVG set
    if n_pca is None:
        n_pca = min(80, n_hvg)                     # richer PCA basis

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] knn:", knn, "t:", t, "n_pca:", n_pca,
              "weighting:", weighting, "exp_weight:", exp_weight)

    # ------------------------------------------------------------------
    # 2️⃣   Variance‑stabilising square‑root transform (Anscombe)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)           # shape (n_cells, n_genes)

    # ------------------------------------------------------------------
    # 3️⃣   Library‑size normalisation in the sqrt‑space (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # X_norm : float32, rows sum to 1; libsize_sqrt : (n_cells,)

    # ------------------------------------------------------------------
    # 4️⃣   HVG selection – only for graph construction
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # simple variance‑based selection
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG count used for graph:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣   Build the cell‑cell graph (graphtools does an internal PCA)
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
    diff_op = graph.diff_op   # row‑stochastic sparse matrix

    # ------------------------------------------------------------------
    # 6️⃣   Diffuse the *full* normalised data
    # ------------------------------------------------------------------
    if weighting == "uniform":
        diffused = _diffuse_average_including_self(X_norm, diff_op, t)
    else:   # linear or exponential weighting
        diffused = _diffuse_weighted_average(
            X_norm,
            diff_op,
            t,
            weighting=weighting,
            exp_factor=exp_weight,
        )

    # ------------------------------------------------------------------
    # 7️⃣   (Optional) blend with the original row‑normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣   Inverse variance‑stabilising transform + restore library size
    # ------------------------------------------------------------------
    # multiply by the original sqrt‑library size (row‑wise)
    diffused = diffused * libsize_sqrt[:, None]

    # square and subtract the constant that was added before the sqrt
    diffused = np.square(diffused) - sqrt_const

    # enforce non‑negativity
    np.maximum(diffused, 0.0, out=diffused)

    # ------------------------------------------------------------------
    # 9️⃣   Gene‑wise rescaling to preserve original column sums (optional)
    # ------------------------------------------------------------------
    if scale_columns:
        diffused = _scale_columns_to_raw(
            diffused,
            X_arr,
            clip=column_scale_clip,
        )

    # ------------------------------------------------------------------
    # 🔟   Conditional shrinkage of very small positive entries (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        diffused = _shrink_small_values_conditional(
            diffused,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 🔢   Final safety – make sure we output non‑negative float32 array
    # ------------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    return diffused.astype(np.float32, copy=False)
