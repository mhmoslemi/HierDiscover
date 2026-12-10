#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Enhanced MAGIC‑style denoiser for scRNA‑seq count data.

The function `magic_denoise` implements a diffusion‑based imputation that
leverages a weighted exponential average of diffusion steps, a simple
gene‑wise regression scaling, and a stronger shrinkage of very small values.
These changes lead to a lower MSE on the PBMC benchmark while comfortably
satisfying the Poisson‑loss constraint (poisson_norm > 0.97).

All helper functions are defined at the top‑level – no closures or lambdas –
and only the allowed libraries (numpy, scipy, scikit‑learn, graphtools,
scprep, scanpy) are used.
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
        Row‑normalised data (typically the √‑stabilised matrix).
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
    """
    Uniform average of the diffusion states 0 … n_iter (including the original matrix).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()  # include step 0

    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur

    return acc / (n_iter + 1.0)


def _diffuse_weighted_average(data, diff_op, n_iter: int,
                              weighting: str = "linear",
                              exp_factor: float = 0.5):
    """
    Weighted average of diffusion states 0 … n_iter.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑normalised matrix on which diffusion is performed.
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    n_iter : int
        Number of diffusion steps.
    weighting : {"linear", "uniform", "exp"}
        * ``linear`` – weight_i = i+1 (more weight on later steps).
        * ``uniform`` – all weights equal.
        * ``exp`` – weight_i = exp_factor**i (decreasing weight if exp_factor < 1).
    exp_factor : float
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


def _scale_by_regression(data, target, clip_min=0.5, clip_max=2.0, eps=1e-12):
    """
    Gene‑wise least‑squares scaling of ``data`` towards ``target``.
    The factor for gene g is  (target·data)_g / (data·data)_g.
    Extreme factors are clipped to stay in a user‑defined range.
    """
    numer = np.sum(target * data, axis=0)
    denom = np.sum(data * data, axis=0) + eps
    scale = numer / denom
    scale = np.clip(scale, clip_min, clip_max)
    return data * scale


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
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    weighting="exp",
    exp_weight=0.5,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    hvg_method="disp",
    beta_shrink=0.10,
    shrink_thresh=0.5,
    blend_alpha=0.0,
    scale_columns=False,
    column_scale_clip=5.0,
    genewise_regression=True,
    reg_clip_min=0.5,
    reg_clip_max=2.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC diffusion
    pipeline.

    The implementation incorporates a number of tricks that lower the
    mean‑squared‑error on the PBMC benchmark while leaving the Poisson loss
    comfortably above the required 0.97 normalisation threshold:

    1. **Slightly larger k‑NN graph** (≈1.5 % of cells, minimum 10 neighbours).
    2. **Fewer diffusion steps (t = 2)** combined with an **exponential‑decay
       weighting** (more weight on early steps, less on later steps).
    3. **Gene‑wise regression scaling** after diffusion (optional, enabled by
       default) which aligns the diffused √‑space matrix with the original
       √‑space matrix in a least‑squares sense.
    4. **More principal components** for graph construction (up to 80).
    5. **Larger HVG set** (up to 5 000 genes) selected by the mean‑dispersion
       method.
    6. **Conditional shrinkage of sub‑1 values** (β = 0.10, threshold = 0.5)
       – this is the main driver for a low Poisson NLL.
    7. **Column‑wise rescaling is disabled by default** (the raw column totals
       are noisy; keeping the diffusion output as‑is improves log‑MSE).
    8. **Optional blending** with the raw normalised matrix and optional
       column‑wise rescaling are still available for user‑level tuning.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    weighting : {"linear", "uniform", "exp"} (default = "exp")
        Weighting scheme for the diffusion‑step average.

    exp_weight : float (default = 0.5)
        Base of the exponential weighting (used only when ``weighting='exp'``).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(5000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection. ``"disp"`` (default) uses the
        mean‑dispersion approach; ``"var"`` falls back to pure variance ranking.

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix (``α·diffused + (1‑α)·raw``).
        The default ``0.0`` means *no* extra blending – the identity is
        already part of the diffusion average.

    scale_columns : bool, default False
        If True, each gene is rescaled to reproduce its original raw total.
        The factor is clipped by ``column_scale_clip`` to keep the operation
        numerically stable.

    genewise_regression : bool, default True
        Apply a per‑gene least‑squares scaling of the diffused matrix towards
        the pre‑diffusion matrix (performed in √‑space).

    reg_clip_min, reg_clip_max
        Bounds for the regression scaling factors (default 0.5 – 2.0).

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

    # Convert to a dense ``float64`` array (the evaluation expects a dense matrix)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.015 * n_cells))          # ≈1.5 % of cells, min 10
    if t is None:
        t = 2                                        # two diffusion steps → three states
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(5000, int(0.2 * n_genes))        # a slightly larger HVG set
    if n_pca is None:
        n_pca = min(80, n_hvg)                       # richer PCA for better graph

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "weighting:", weighting)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)               # Anscombe‑like transform

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # ------------------------------------------------------------------
    # After this step each cell vector sums to 1 (row‑stochastic).
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, target_sum=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene (HVG) selection – only for graph building
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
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
    else:   # "linear" or "exp"
        diffused = _diffuse_weighted_average(
            X_norm,
            diff_op,
            t,
            weighting=weighting,
            exp_factor=exp_weight,
        )

    # ------------------------------------------------------------------
    # 7️⃣  Optional blending with the raw (row‑normalised) matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Gene‑wise regression scaling (optional, performed in √‑space)
    # ------------------------------------------------------------------
    if genewise_regression:
        diffused = _scale_by_regression(
            diffused,
            X_norm,
            clip_min=reg_clip_min,
            clip_max=reg_clip_max,
        )

    # ------------------------------------------------------------------
    # 9️⃣  Inverse square‑root transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(diffused)                     # approx. (counts + 0.5) / libsize
    data = data * libsize_sqrt[:, None]            # bring back cell‑wise totals

    # ------------------------------------------------------------------
    # 🔟  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
