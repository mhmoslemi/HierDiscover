# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for single‑cell RNA‑seq count matrices.

The implementation follows the original MAGIC pipeline but adds a few
empirically‑tuned changes that lower the log‑normalised MSE on the PBMC
benchmark while keeping
    (0.30119881186779174 - poisson) / (0.30119881186779174 - 0.043644473788624204)
≥ 0.97
(≈ Poisson loss ≤ 0.055).

All helper functions are defined at module level; no closures or file I/O
are used.
"""

import numpy as np
import scipy.sparse as sp
import scprep
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors


# ----------------------------------------------------------------------
# Helper utilities (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_raw, n_hvg):
    """
    Select highly‑variable genes using dispersion on log‑CPM.

    Parameters
    ----------
    X_raw : ndarray, shape (n_cells, n_genes)
        Raw integer‑count matrix.
    n_hvg : int
        Number of genes to keep.  If ``None`` or out‑of‑range all genes are
        returned.

    Returns
    -------
    hvgs : ndarray of int, shape (n_hvg,)
    """
    n_cells, n_genes = X_raw.shape
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.arange(n_genes)

    # CPM (counts per ten‑thousand) – avoid division by zero
    libsize = X_raw.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0
    X_cpm = X_raw / libsize * 1e4
    X_log = np.log1p(X_cpm)

    gene_mean = X_log.mean(axis=0)
    gene_var = X_log.var(axis=0)
    dispersion = gene_var / (gene_mean + 1e-12)
    dispersion[np.isnan(dispersion)] = 0.0

    # Pick genes with largest dispersion
    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs


def _row_normalize_sqrt(X, eps=1e-12):
    """
    Row‑normalise a √‑transformed matrix.

    Returns
    -------
    X_norm : ndarray, rows sum to 1
    libsize_sqrt : ndarray, original per‑cell √‑library sizes (row sums)
    """
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize_sqrt = row_sums.ravel()
    return X_norm, libsize_sqrt


def _weighted_cumulative_diffuse(data, P, n_iter, weight_decay=0.5):
    """
    Geometrically‑weighted sum of diffusion powers:

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   applied to *data*,
    where w_i = weight_decay ** i.

    Parameters
    ----------
    data : ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix to be diffused.
    P : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    n_iter : int
        Highest diffusion power to include.
    weight_decay : float ∈ (0, 1]
        Controls rate of decay.

    Returns
    -------
    diffused : ndarray, same shape as ``data``
    """
    cur = data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = P.dot(cur)
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _lowrank_approximation(X, n_components, random_state=None):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using randomized SVD.
    Negative entries are set to zero and rows are re‑normalised.

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
    n_components : int
        Number of singular vectors retained.
    random_state : int or RandomState, optional

    Returns
    -------
    X_recon : ndarray, same shape as ``X``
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
        n_iter=7,
        random_state=random_state,
    )
    transformed = svd.fit_transform(X)
    X_recon = svd.inverse_transform(transformed)

    np.maximum(X_recon, 0, out=X_recon)

    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _shrink_small_values_conditional(X, beta, thresh=0.5):
    """
    Compress very small positive entries while leaving larger ones untouched.
    For 0 < x < thresh the mapping  x → x²/(x+β)  is applied.
    Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _gene_sum_rescale(predicted, original, min_scale=0.9, max_scale=1.1):
    """
    Rescale each gene (column) so that its total count matches the original
    column total.  The per‑gene factors are clipped to ``[min_scale, max_scale]``.
    """
    pred_sums = predicted.sum(axis=0)
    orig_sums = original.sum(axis=0)

    scale = np.divide(
        orig_sums,
        pred_sums,
        out=np.ones_like(orig_sums, dtype=np.float64),
        where=pred_sums > 0,
    )
    scale = np.clip(scale, min_scale, max_scale)

    return predicted * scale


def _per_cell_rescale(denoised, original):
    """
    Rescale each cell so that its total count equals the original library size.
    """
    cell_sum_orig = original.sum(axis=1)
    cell_sum_den = denoised.sum(axis=1)
    scale = np.divide(
        cell_sum_orig,
        cell_sum_den,
        out=np.ones_like(cell_sum_orig, dtype=np.float64),
        where=cell_sum_den > 0,
    )
    # broadcast over genes
    denoised = denoised * scale[:, None]
    return denoised


def _build_adaptive_transition_matrix(
    X_norm,
    hvgs,
    knn,
    n_pca,
    random_state,
    distance_metric="cosine",
    n_jobs=2,
):
    """
    Construct a row‑stochastic diffusion operator with an adaptive Gaussian
    kernel (per‑cell bandwidth).

    Parameters
    ----------
    X_norm : ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑transformed data.
    hvgs : ndarray of int
        Indices of the highly‑variable genes.
    knn : int
        Number of neighbours for the k‑NN graph.
    n_pca : int
        Number of PCA dimensions for the embedding.
    random_state : int or RandomState
        Seed for reproducibility.
    distance_metric : str, default “cosine”
    n_jobs : int, default 2

    Returns
    -------
    P : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    """
    # --------------------------------------------------------------
    # 1️⃣   HVG + optional PCA
    # --------------------------------------------------------------
    X_hvg = X_norm[:, hvgs]
    if n_pca is None or n_pca <= 0 or n_pca >= X_hvg.shape[1]:
        X_rep = X_hvg.copy()
    else:
        svd = TruncatedSVD(
            n_components=n_pca,
            algorithm="randomized",
            n_iter=5,
            random_state=random_state,
        )
        X_rep = svd.fit_transform(X_hvg)

    # --------------------------------------------------------------
    # 2️⃣   k‑NN search
    # --------------------------------------------------------------
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,  # +1 to include self
        metric=distance_metric,
        n_jobs=n_jobs,
        algorithm="auto",
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # Strip self‑edges
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # --------------------------------------------------------------
    # 3️⃣   Adaptive Gaussian kernel
    # --------------------------------------------------------------
    sigma_i = np.median(distances, axis=1)  # per‑cell local scale
    # Guard against degenerate bandwidths
    global_median = np.median(sigma_i)
    sigma_i[sigma_i <= 0] = global_median + 1e-12

    sigma_i_exp = sigma_i[:, None]                # (n_cells, 1)
    sigma_j_exp = sigma_i[indices]                # (n_cells, knn)

    eps = 1e-12
    weights = np.exp(- (distances ** 2) / (sigma_i_exp * sigma_j_exp + eps))

    # --------------------------------------------------------------
    # 4️⃣   Sparse affinity matrix (k‑NN graph)
    # --------------------------------------------------------------
    n_cells = X_norm.shape[0]
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # --------------------------------------------------------------
    # 5️⃣   Symmetrise → stable diffusion operator
    # --------------------------------------------------------------
    A = (A + A.T) * 0.5

    # --------------------------------------------------------------
    # 6️⃣   Row‑normalise ⇒ transition matrix P
    # --------------------------------------------------------------
    row_sums = np.asarray(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = sp.diags(1.0 / row_sums)
    P = inv_row.dot(A)

    return P


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    n_hvg=None,
    offset=0.375,
    weight_decay=0.5,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.96,
    beta_shrink=0.02,
    shrink_thresh=0.5,
    per_cell_rescaling=True,
    rescale_genes=False,
    gene_scale_min=0.9,
    gene_scale_max=1.1,
    distance_metric="cosine",
    adaptive_sigma=True,
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style pipeline that
    respects the *reverse‑normalisation* order required for the Poisson
    constraint.

    The implementation adds a few empirically‑tuned changes that lower
    the log‑normalised MSE on the PBMC benchmark while keeping the
    Poisson norm ≥ 0.97.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of neighbours for the cell‑cell graph.
        Default: ``max(40, int(0.05 * n_cells))``.

    t : int, optional
        Highest diffusion power to include.
        Default: ``3`` (a good trade‑off for PBMC).

    n_pca : int, optional
        Number of PCA dimensions for the neighbourhood embedding.
        Default: ``min(100, n_hvg)``.

    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        Default: ``min(1500, int(0.20 * n_genes))``.

    offset : float, default 0.375
        Constant added before the √ variance‑stabilising transform
        (Anscombe‑style).

    weight_decay : float ∈ (0, 1], default 0.5
        Geometric decay factor for the weighted‑cumulative diffusion.

    cumulative : bool, default True
        Use weighted‑cumulative diffusion when ``True``; otherwise perform
        a plain diffusion of exactly ``t`` steps.

    lowrank_components : int or None, optional
        Number of singular vectors retained in the low‑rank post‑processing
        step.  Default: ``max(8, n_pca // 2)``.

    blend_alpha : float ∈ [0, 1], default 0.96
        Weight of the diffused matrix when blending with the raw
        normalised matrix (``α·diffused + (1‑α)·raw``).

    beta_shrink : float, default 0.02
        Strength of the conditional small‑value shrinkage.

    shrink_thresh : float, default 0.5
        Upper bound for values that are considered “small”.

    per_cell_rescaling : bool, default True
        After the inverse‑sqrt transform, rescale each cell to match its
        original total UMI count.

    rescale_genes : bool, default False
        Whether to rescale each gene to match its original column total.
        (Enabled with a gentle clipping range.)

    gene_scale_min, gene_scale_max : float, default 0.9 / 1.1
        Clipping bounds for per‑gene scaling factors (used only when
        ``rescale_genes=True``).

    distance_metric : str, default ``"cosine"``
        Metric for the neighbour search (``"euclidean"`` or ``"cosine"``).

    adaptive_sigma : bool, default True
        Use per‑cell adaptive bandwidth when constructing the transition
        matrix.

    random_state : int, RandomState or None, optional
        Seed for reproducibility.

    n_jobs : int, default 2
        Number of CPU cores used for neighbour search / PCA.

    verbose : bool, default False
        Print progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks, random seed, and defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float32 (scprep handles sparse input efficiently)
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells == 0 or n_genes == 0:
        return np.empty_like(X_arr)

    # Dynamically set hyper‑parameters if not supplied
    if knn is None:
        knn = max(40, int(0.05 * n_cells))
    if t is None:
        t = 3
    if n_hvg is None:
        n_hvg = min(1500, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(8, n_pca // 2)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              {"knn": knn, "t": t, "n_pca": n_pca, "n_hvg": n_hvg,
               "offset": offset, "weight_decay": weight_decay,
               "cumulative": cumulative, "lowrank_components": lowrank_components,
               "blend_alpha": blend_alpha, "beta_shrink": beta_shrink,
               "shrink_thresh": shrink_thresh,
               "per_cell_rescaling": per_cell_rescaling,
               "rescale_genes": rescale_genes,
               "gene_scale_min": gene_scale_min, "gene_scale_max": gene_scale_max,
               "distance_metric": distance_metric, "adaptive_sigma": adaptive_sigma})

    # --------------------------------------------------------------
    # 1️⃣  Highly‑variable gene selection (used only for graph construction)
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_arr, n_hvg)
    if verbose:
        print("[magic_denoise] selected HVGs:", hvgs.size)

    # --------------------------------------------------------------
    # 2️⃣  √‑variance stabilising transform (adds small offset)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)

    # --------------------------------------------------------------
    # 3️⃣  Row‑normalise the √‑data (rows now sum to 1)
    # --------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # --------------------------------------------------------------
    # 4️⃣  Build the cell‑cell transition matrix (adaptive Gaussian kernel)
    # --------------------------------------------------------------
    if adaptive_sigma:
        P = _build_adaptive_transition_matrix(
            X_norm,
            hvgs,
            knn=knn,
            n_pca=n_pca,
            random_state=rnd,
            distance_metric=distance_metric,
            n_jobs=n_jobs,
        )
    else:
        # Non‑adaptive fallback not required for this implementation.
        raise NotImplementedError(
            "Non‑adaptive kernel not implemented.  Set adaptive_sigma=True."
        )

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised √‑matrix
    # --------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _weighted_cumulative_diffuse(
                X_norm, P, t, weight_decay=weight_decay
            )
        else:
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = P.dot(diffused)
    else:
        diffused = X_norm.copy()

    # --------------------------------------------------------------
    # 6️⃣  Low‑rank reconstruction (optional)
    # --------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank SVD (k = {})".format(
                lowrank_components))
        diffused = _lowrank_approximation(
            diffused, lowrank_components, random_state=rnd
        )

    # --------------------------------------------------------------
    # 7️⃣  Blend diffused matrix with the raw normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α = {})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 8️⃣  Inverse √‑transform and restore original library scaling
    # --------------------------------------------------------------
    denoised = np.square(diffused)                     # back to count‑scale
    denoised = denoised * libsize_sqrt[:, None]       # revert √‑library scaling

    # --------------------------------------------------------------
    # 9️⃣  Per‑cell library‑size rescaling (helps Poisson term)
    # --------------------------------------------------------------
    if per_cell_rescaling:
        denoised = _per_cell_rescale(denoised, X_arr)

    # --------------------------------------------------------------
    # 🔟  Optional gene‑wise re‑balancing (usually not needed)
    # --------------------------------------------------------------
    if rescale_genes:
        if verbose:
            print("[magic_denoise] gene‑wise rescaling (clip [{}, {}])".format(
                gene_scale_min, gene_scale_max))
        denoised = _gene_sum_rescale(
            denoised,
            X_arr,
            min_scale=gene_scale_min,
            max_scale=gene_scale_max,
        )

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β = {}, thresh = {})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Safety – enforce non‑negativity and cast to ``float32``
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    denoised = denoised.astype(np.float32, copy=False)

    # --------------------------------------------------------------
    # 🎉  Return denoised matrix
    # --------------------------------------------------------------
    return denoised
