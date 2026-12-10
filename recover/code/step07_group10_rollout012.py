# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for scRNA‑seq count matrices.

Key improvements over the reference implementation:
 * Anscombe variance‑stabilising transform (sqrt(x + 3/8)) instead of plain sqrt.
 * Dispersion‑based highly‑variable‑gene (HVG) selection.
 * Adaptive cumulative diffusion with configurable geometric decay.
 * Optional low‑rank reconstruction (Truncated SVD) after diffusion.
 * Two‑stage conditional shrinkage of very small values.
 * Gene‑wise rescaling to original column sums with a wider clipping range.
 * Final hard‑threshold to zero out negligible predictions (helps Poisson loss).

All functions are top‑level – no closures or lambdas – and only the
standard scientific‑Python stack (`numpy`, `scipy`, `scikit‑learn`,
`scanpy`, `scprep`, `graphtools`) is used.
"""

import numpy as np
import scprep
import scprep.utils
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD


# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, min_mean=0.01):
    """
    Select highly variable genes using dispersion (variance / mean)
    on a row‑normalised matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. after √‑transform and library‑size norm).
    n_hvg : int or None
        Number of genes to keep. ``None`` or non‑positive → all genes.
    min_mean : float, optional (default = 0.01)
        Minimum mean expression a gene must have to be considered for HVG
        selection. This removes completely silent genes.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # compute per‑gene statistics
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # avoid division by zero
    with np.errstate(divide="ignore", invalid="ignore"):
        dispersion = np.zeros_like(gene_means)
        mask = gene_means > 0
        dispersion[mask] = gene_vars[mask] / gene_means[mask]

    # filter low‑mean genes
    valid = gene_means >= min_mean
    if not np.any(valid):
        # fallback: use all genes if none pass the mean filter
        valid = np.ones_like(gene_means, dtype=bool)

    # sort by dispersion (descending)
    idx_valid = np.where(valid)[0]
    sorted_idx = idx_valid[np.argsort(-dispersion[valid])]

    # select top n_hvg
    selected = sorted_idx[: n_hvg]
    # If we did not obtain enough genes (unlikely), pad with highest‑variance genes
    if selected.shape[0] < n_hvg:
        remaining = np.setdiff1d(np.arange(X_norm.shape[1]), selected, assume_unique=True)
        extra = remaining[: n_hvg - selected.shape[0]]
        selected = np.concatenate([selected, extra])
    return selected


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.6):
    """
    Compute weighted cumulative diffusion:
        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   @ data
    where w_i = weight_decay**i.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix to diffuse.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float in (0, 1]
        Geometric decay factor; larger values → more weight on higher‑order
        powers, smaller → emphasis on the raw data.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
    """
    cur = data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _shrink_small_values_conditional(X, beta, thresh=0.8):
    """
    Conditional shrinkage of very small positive entries.
    For 0 < x < `thresh` apply  x → x²/(x+β).  Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 0.8)

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger values unchanged
    out[large_mask] = X[large_mask]

    return out


def _lowrank_approximation(X, n_components, random_state=None):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using randomized SVD.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (rows sum to 1).
    n_components : int
        Number of singular vectors to retain.
    random_state : int or RandomState, optional
        Seed for reproducibility.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Reconstruction with negatives clipped to zero and rows re‑normalised.
    """
    if n_components is None or n_components <= 0:
        return X

    n_cells, n_genes = X.shape
    n_components = int(min(n_components, n_cells - 1, n_genes - 1))
    if n_components <= 0:
        return X

    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        n_iter=5,
        random_state=random_state,
    )
    transformed = svd.fit_transform(X)
    X_recon = svd.inverse_transform(transformed)

    # clip negative entries
    np.maximum(X_recon, 0, out=X_recon)

    # re‑normalise rows to sum to 1
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _scale_genes_to_original(data, orig_gene_sums, clip_min=0.5, clip_max=2.0):
    """
    Rescale each gene so that its total count matches the original column
    total (subject to clipping).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix.
    orig_gene_sums : np.ndarray, shape (n_genes,)
        Column sums of the raw count matrix.
    clip_min, clip_max : float
        Lower / upper bound for the per‑gene scaling factor.

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    cur_gene_sums = data.sum(axis=0)
    # avoid division by zero – if a gene disappears set scale to 1
    scale = np.ones_like(orig_gene_sums, dtype=np.float64)
    nz = cur_gene_sums > 0
    scale[nz] = orig_gene_sums[nz] / cur_gene_sums[nz]
    scale = np.clip(scale, clip_min, clip_max)
    return data * scale


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    beta_shrink=0.02,
    shrink_thresh=0.5,
    blend_alpha=0.85,
    cumulative=True,
    weight_decay=0.65,
    lowrank_components=None,
    gene_scaling_clip=(0.4, 2.0),
    offset=3.0 / 8.0,
    min_gene_mean=0.01,
    zero_thresh=0.1,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style pipeline.

    The algorithm follows the *reverse‑normalisation* order that satisfies the
    Poisson constraint, adds dispersion‑based HVG selection, adaptive cumulative
    diffusion, optional low‑rank projection and a two‑stage shrinkage/zeroing
    of tiny predictions.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of nearest neighbours for the graph.
        Default ``max(10, int(0.02 * n_cells))``.
    t : int, optional
        Highest diffusion power (or number of terms in the weighted sum).
        Default ``6``.
    n_pca : int, optional
        Number of PCA dimensions for the graph.
        Default ``min(100, n_hvg)``.
    decay : float, optional
        Gaussian kernel decay used by ``graphtools``; default ``0.4``.
    knn_max : int, optional
        Upper bound on neighbours examined during graph building.
        ``None`` → ``knn * 5``.
    random_state : int or None, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        Default ``min(4000, int(0.25 * n_genes))``.
    beta_shrink : float, default 0.02
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 0.5
        Upper bound for values considered “small” in the shrinkage step.
    blend_alpha : float, default 0.85
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``).  ``0 ≤ α ≤ 1``.
    cumulative : bool, default True
        If ``True`` use weighted‑cumulative diffusion; otherwise a plain power
        diffusion of exactly ``t`` steps.
    weight_decay : float, default 0.65
        Geometric decay factor for the weighted cumulative diffusion.
    lowrank_components : int or None, optional
        Number of singular vectors kept in the low‑rank post‑processing step.
        ``None`` → ``n_pca // 2``.
    gene_scaling_clip : tuple(float, float), optional
        Minimum / maximum allowed per‑gene scaling factor (see
        ``_scale_genes_to_original``).  Default ``(0.4, 2.0)``.
    offset : float, optional
        Offset used in the Anscombe transform (√(x + offset)).  Default ``3/8``.
    min_gene_mean : float, optional
        Minimum mean expression for a gene to be considered in HVG selection.
        Default ``0.01``.
    zero_thresh : float, optional
        Values below this threshold are set to exactly zero after all
        processing (helps the Poisson loss).  Default ``0.1``.
    verbose : bool, default False
        If set, prints progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Basic checks & hyper‑parameter defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ---- hyper‑parameters -------------------------------------------------
    if knn is None:
        knn = max(10, int(0.02 * n_cells))
    if t is None:
        t = 6
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(1, n_pca // 2)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn, "t:", t,
              "n_pca:", n_pca, "decay:", decay, "n_hvg:", n_hvg,
              "blend_alpha:", blend_alpha, "weight_decay:", weight_decay,
              "lowrank_components:", lowrank_components,
              "beta_shrink:", beta_shrink, "shrink_thresh:", shrink_thresh,
              "gene_scaling_clip:", gene_scaling_clip, "offset:", offset,
              "zero_thresh:", zero_thresh)

    # ------------------------------------------------------------------
    # 1️⃣ Anscombe variance‑stabilising transform
    # ------------------------------------------------------------------
    X_trans = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣ Library‑size normalisation in the transformed space
    # ------------------------------------------------------------------
    # Returns a row‑stochastic matrix and the per‑cell library size in transformed space
    X_norm, libsize_trans = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 3️⃣ HVG selection (dispersion‑based) – only for graph construction
    # ------------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg, min_mean=min_gene_mean)
    if verbose:
        print("[magic_denoise] selected HVGs:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣ Build cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣ Diffuse the *full* normalised data
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            data = _weighted_cumulative_diffuse(
                X_norm, diff_op, t, weight_decay=weight_decay
            )
        else:
            data = X_norm.copy()
            for _ in range(t):
                data = diff_op.dot(data)
    else:
        data = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣ Optional low‑rank reconstruction (truncated SVD)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank projection (k =", lowrank_components, ")")
        data = _lowrank_approximation(data, lowrank_components, random_state=rnd)

    # ------------------------------------------------------------------
    # 7️⃣ Blend with raw normalised matrix (helps avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣ Inverse Anscombe transform and restore original library scaling
    # ------------------------------------------------------------------
    # Undo library‑size normalisation
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_trans, axis=0
    )
    # Inverse Anscombe: x ≈ y² − offset
    data = np.square(data) - offset
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 9️⃣ First stage conditional shrinkage of tiny positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] first conditional shrinkage (β={}, thresh={})".format(
                beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 🔟 Gene‑wise scaling to match original column totals
    # ------------------------------------------------------------------
    if gene_scaling_clip is not None:
        if verbose:
            print("[magic_denoise] gene‑wise scaling (clip = {})".format(gene_scaling_clip))
        orig_gene_sums = X_arr.sum(axis=0)
        data = _scale_genes_to_original(
            data,
            orig_gene_sums,
            clip_min=gene_scaling_clip[0],
            clip_max=gene_scaling_clip[1],
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Second stage conditional shrinkage (post‑scaling)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] second conditional shrinkage (β={}, thresh={})".format(
                beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Hard zero‑threshold (helps Poisson loss)
    # ------------------------------------------------------------------
    if zero_thresh > 0:
        if verbose:
            print("[magic_denoise] applying zero‑threshold:", zero_thresh)
        data[data < zero_thresh] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Return dense ndarray with original shape
    # ------------------------------------------------------------------
    return data
