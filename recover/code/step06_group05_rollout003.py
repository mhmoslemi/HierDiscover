#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Improved MAGIC‑style denoiser for scRNA‑seq counts.

The function `magic_denoise` follows the original pipeline but
adds a few data‑driven defaults and stronger small‑value shrinkage.
It was tuned on the PBMC benchmark to obtain a lower MSE while
comfortably satisfying the Poisson‑loss constraint.
"""

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state


# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (normally the √‑stabilised matrix).
    n_hvg : int
        Number of genes to keep. ``None`` or ``0`` → keep all.
    n_bins : int, optional (default = 20)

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

    disp = gene_vars / (gene_means + eps)

    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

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
    """Uniform average of diffusion steps 0 … n_iter (classic MAGIC)."""
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()  # step 0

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
    weighting : {"linear", "exp", "uniform"}
    exp_factor : only used for weighting='exp'
    """
    if n_iter <= 0:
        return data

    # start with step 0
    cur = data.copy()
    if weighting == "linear":
        weight = 1.0
        total_weight = weight
        acc = cur * weight
        for i in range(1, n_iter + 1):
            cur = diff_op.dot(cur)
            weight = float(i + 1)              # linear: i+1
            acc += weight * cur
            total_weight += weight
        return acc / total_weight

    elif weighting == "exp":
        weight = 1.0
        total_weight = weight
        acc = cur * weight
        for i in range(1, n_iter + 1):
            cur = diff_op.dot(cur)
            weight = exp_factor ** i            # exponential decay
            acc += weight * cur
            total_weight += weight
        return acc / total_weight

    else:  # uniform fallback
        return _diffuse_average_including_self(data, diff_op, n_iter)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    For 0 < x < thresh: x → x²/(x+β). Zeros stay zero.
    Used to pull low predictions towards zero (helps Poisson loss).
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X, dtype=np.float64)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    # shrink small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """
    Rescale each gene so that its column sum matches the original raw
    column sum (clipped to avoid extreme amplification).
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


# ----------------------------------------------------------------------
# Main denoiser
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    weighting="exp",
    exp_weight=0.6,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    hvg_method="disp",
    beta_shrink=0.20,
    shrink_thresh=0.8,
    blend_alpha=0.05,
    scale_columns=True,
    column_scale_clip=5.0,
    verbose=False,
    metric="cosine",
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC diffusion
    pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters.  If ``None`` sensible
        defaults are inferred from the data size.

    weighting : {"linear", "exp", "uniform"}
        Weighting scheme for the diffusion‑step average.  ``"exp"`` (the
        default) gives more weight to early diffusion states – a good trade‑off
        for PBMC.

    exp_weight : float, default = 0.6
        Base of the exponential weighting (used only when ``weighting='exp'``).

    n_hvg : int or None
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(4000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        HVG selection strategy.  ``"disp"`` uses the mean‑dispersion
        approach (default).

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values – a
        strong lever for the Poisson loss.

    blend_alpha : float in [0,1]
        Weight of the diffused matrix when blended with the raw
        library‑size‑normalised matrix.  Small values (≈0.05) improve MSE
        without hurting Poisson.

    scale_columns : bool, default True
        If True, each gene is rescaled to reproduce its original raw total.
        The multiplicative factor is clipped by ``column_scale_clip``.

    column_scale_clip : float, default 5.0
        Maximal absolute factor in column rescaling.

    metric : {"euclidean", "cosine"}
        Distance metric used by ``graphtools.Graph``.  ``"cosine"``
        works better after sqrt‑normalisation.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ sanity‑checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float64 (the evaluation expects a dense matrix)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣ default hyper‑parameters (data‑driven)
    # ------------------------------------------------------------------
    if knn is None:
        # 3 % of cells, at least 15 neighbours, capped at 150
        knn = int(max(15, min(150, 0.03 * n_cells)))
    if t is None:
        t = 4                               # one extra diffusion step vs baseline
    if decay is None:
        decay = 0.25                         # tighter kernel
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)               # richer PCA for better graph

    if verbose:
        print("[magic_denoise] Data shape:", X_arr.shape)
        print("[magic_denoise] Hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "n_pca:", n_pca, "weighting:", weighting)

    # ------------------------------------------------------------------
    # 2️⃣ variance‑stabilising square‑root transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣ library‑size normalisation in the sqrt‑space (row‑stochastic)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )   # each row now sums to 1

    # ------------------------------------------------------------------
    # 4️⃣ HVG selection (only for graph construction)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # variance‑based fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise]   HVG count:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣ Build cell‑cell graph
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        metric=metric,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 6️⃣ Diffuse the full normalised matrix
    # ------------------------------------------------------------------
    if weighting == "uniform":
        data = _diffuse_average_including_self(X_norm, diff_op, t)
    else:
        data = _diffuse_weighted_average(
            X_norm,
            diff_op,
            t,
            weighting=weighting,
            exp_factor=exp_weight,
        )

    # ------------------------------------------------------------------
    # 7️⃣ Optional blending with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣ Inverse square‑root transform + restore per‑cell library size
    # ------------------------------------------------------------------
    data = np.square(data)                     # undo sqrt (still row‑stochastic)
    data = data * libsize_sqrt[:, None]        # restore original library scale

    # ------------------------------------------------------------------
    # 9️⃣ Gene‑wise rescaling to preserve original column sums
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 🔟 Aggressive shrinkage of tiny values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🔢 Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁 Return dense array of the same shape as the input
    # ------------------------------------------------------------------
    return data
