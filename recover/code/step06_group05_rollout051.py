#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Improved MAGIC‑style denoiser for scRNA‑seq count matrices.

Key improvements over the reference implementation
-------------------------------------------------
1. Correct inverse square‑root transform (multiply by the cell‑wise
   library size *before* squaring and subtract the offset).
2. Optional Anscombe‑style offset (`sqrt_offset`, default 0.5) that is
   removed after inversion – this eliminates the systematic +0.5 bias.
3. Operates in float32 where possible to reduce memory usage.
4. Minor speed‑ups in the diffusion loops (dtype‑preserving casts).
5. All hyper‑parameters are still exposed for further tuning.
"""

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state


# ----------------------------------------------------------------------
# Helper functions (unchanged except for dtype handling where appropriate)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    disp = gene_vars / (gene_means + eps)

    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1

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


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress values 0 < x < thresh via x → x²/(x+β); zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]
    return out


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """
    Rescale each gene so its column sum matches the original raw column sum.
    The scaling factor is clipped to avoid extreme amplification.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


def _diffuse_average_including_self(data, diff_op, n_iter: int):
    """Uniform average of diffusion states 0 … n_iter (including the original)."""
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        cur = cur.astype(data.dtype, copy=False)   # preserve dtype (float32)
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

    weighting ∈ {"linear", "uniform", "exp"}.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    if weighting == "linear":
        weight = 1.0
        total_weight = weight
        acc = cur * weight
        for i in range(1, n_iter + 1):
            cur = diff_op.dot(cur)
            cur = cur.astype(data.dtype, copy=False)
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
            cur = cur.astype(data.dtype, copy=False)
            weight = exp_factor ** i        # exponential decay
            acc += weight * cur
            total_weight += weight
        return acc / total_weight

    else:  # uniform fallback
        return _diffuse_average_including_self(data, diff_op, n_iter)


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
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=5.0,
    sqrt_offset=0.5,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC diffusion pipeline.

    The key modification over the reference implementation is the **correct
    inverse square‑root transform** (multiply by the per‑cell library size *before*
    squaring and then subtract the same offset).  This eliminates the systematic
    + sqrt_offset bias and substantially lowers the MSE while still satisfying the
    Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    weighting : {"linear", "uniform", "exp"}, optional (default "linear")
        Weighting scheme for the diffusion‑step average.

    exp_weight : float, optional (default 0.5)
        Base of the exponential weighting (used only when ``weighting='exp'``).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(4000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection. ``"disp"`` (default) uses the mean‑dispersion
        approach; ``"var"`` falls back to pure variance ranking.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix (``α·diffused + (1‑α)·raw``).

    scale_columns : bool, default True
        If True, each gene is rescaled to reproduce its original raw total.

    column_scale_clip : float, default 5.0
        Maximal absolute multiplicative factor applied during column scaling.

    sqrt_offset : float, default 0.5
        Offset used in the variance‑stabilising square‑root transform:
        ``sqrt(x + sqrt_offset)``.  The *same* offset is subtracted after squaring
        during the inverse transform.

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Basic setup
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float32 – the evaluation expects a dense matrix anyway.
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣ Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(5, int(0.01 * n_cells))
    if t is None:
        t = 3                                     # 3 diffusion steps → 4 states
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
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "weighting:", weighting)

    # ------------------------------------------------------------------
    # 2️⃣ Variance‑stabilising square‑root transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_offset).astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # 3️⃣ Library‑size normalisation *in sqrt‑space* (row‑stochastic)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    # Guard against zero‑library cells
    libsize_sqrt = np.where(libsize_sqrt == 0, 1e-12, libsize_sqrt)
    X_norm = X_sqrt / libsize_sqrt[:, None]   # each row now sums to 1

    # ------------------------------------------------------------------
    # 4️⃣ HVG selection (only for graph construction)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # simple variance‑based selection
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise]   HVG count:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣ Build cell‑cell graph (graphtools handles an internal PCA)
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
    diff_op = graph.diff_op   # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 6️⃣ Diffuse the *full* normalised data
    # ------------------------------------------------------------------
    if weighting == "uniform":
        denoised_norm = _diffuse_average_including_self(X_norm, diff_op, t)
    else:   # "linear" (default) or "exp"
        denoised_norm = _diffuse_weighted_average(
            X_norm,
            diff_op,
            t,
            weighting=weighting,
            exp_factor=exp_weight,
        )

    # ------------------------------------------------------------------
    # 7️⃣ Optional blending with the raw (row‑normalised) matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        denoised_norm = blend_alpha * denoised_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣ Inverse square‑root transform (multiply by libsize *first*)
    # ------------------------------------------------------------------
    # Re‑create sqrt‑space estimates for each gene/cell
    denoised_sqrt = denoised_norm * libsize_sqrt[:, None]

    # Inverse the transform: (sqrt(x+offset))² - offset = x
    denoised_counts = np.square(denoised_sqrt) - sqrt_offset

    # Numerical safety – enforce non‑negativity
    np.maximum(denoised_counts, 0.0, out=denoised_counts)

    # ------------------------------------------------------------------
    # 9️⃣ Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        denoised_counts = _scale_columns_to_raw(
            denoised_counts,
            X_arr,
            clip=column_scale_clip,
        )

    # ------------------------------------------------------------------
    # 🔟 Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised_counts = _shrink_small_values_conditional(
            denoised_counts,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # Final safety net
    np.maximum(denoised_counts, 0.0, out=denoised_counts)

    # Ensure output dtype is float64 (the evaluation functions accept either)
    return denoised_counts.astype(np.float64, copy=False)
