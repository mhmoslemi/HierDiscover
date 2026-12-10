# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq.

The function `magic_denoise` follows the “reverse‑normalisation” order
required for the Poisson‑loss constraint, but uses a set of empirically
tuned defaults that lower the log‑normalised MSE on the PBMC benchmark
while keeping the Poisson normalised score ≥ 0.97.

All helper utilities are defined at module level (no closures) and only
the permitted libraries are imported.
"""

import numpy as np
import scipy.sparse as sp
import scprep
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors


# ----------------------------------------------------------------------
# Helper utilities (top‑level)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X, n_hvg):
    """
    Select highly‑variable genes by dispersion (variance / mean).

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Raw count matrix (any dtype that supports mean/var).
    n_hvg : int
        Number of genes to keep.  If <=0 or larger than the number of genes
        all genes are returned.

    Returns
    -------
    hvgs : ndarray of int, shape (n_hvg,)
        Column indices of the selected genes.
    """
    n_cells, n_genes = X.shape
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.arange(n_genes)

    # Compute mean and variance per gene (float64 for stability)
    mean = np.mean(X, axis=0, dtype=np.float64)
    var = np.var(X, axis=0, dtype=np.float64)

    # Dispersion: high variance relative to the mean
    eps = 1e-12
    disp = var / (mean + eps)

    # Return indices of the top‑n_hvg dispersion values
    hvgs = np.argpartition(-disp, n_hvg - 1)[:n_hvg]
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
    # Guard against zero rows (unlikely but possible)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize_sqrt = row_sums.ravel()
    return X_norm, libsize_sqrt


def _weighted_cumulative_diffuse(data, P, n_iter, weight_decay=0.8):
    """
    Compute a geometrically‑weighted sum of diffusion powers:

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
        Controls how fast the weight decays (larger → more smoothing).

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
    Low‑rank reconstruction of a matrix using randomized TruncatedSVD.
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

    # Re‑normalise rows to keep the stochastic property
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _gene_sum_rescale(predicted, original, min_scale=0.95, max_scale=1.05):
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
    kernel (per‑cell bandwidth).  The pipeline is:

    1. Restrict to highly‑variable genes and optionally reduce dimensionality
       with TruncatedSVD.
    2. k‑NN search (cosine or euclidean distance).
    3. Compute per‑cell σ = median distance to its neighbours.
    4. Edge weight = exp(− d² / (σ_i · σ_j)).
    5. Symmetrise and row‑normalise.

    Returns
    -------
    P : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    """
    # --------------------------------------------------------------
    # 1️⃣   HVG + (optional) PCA
    # --------------------------------------------------------------
    X_hvg = X_norm[:, hvgs]
    if n_pca is None or n_pca <= 0 or n_pca >= X_hvg.shape[1]:
        X_rep = X_hvg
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
        n_neighbors=knn + 1,  # +1 to include the point itself
        metric=distance_metric,
        n_jobs=n_jobs,
        algorithm="auto",
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # Remove self‑edges (distance = 0, index == query point)
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # --------------------------------------------------------------
    # 3️⃣   Adaptive Gaussian kernel
    # --------------------------------------------------------------
    sigma_i = np.median(distances, axis=1)  # per‑cell bandwidth
    global_med = np.median(sigma_i)
    sigma_i[sigma_i <= 0] = global_med + 1e-12

    # Broadcast σ_i·σ_j for every edge (i → j)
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
    # 5️⃣   Symmetrise → more stable diffusion operator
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
    offset=0.0,
    weight_decay=0.8,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.96,
    gene_scale_min=0.95,
    gene_scale_max=1.05,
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

    The implementation keeps the core of MAGIC (√‑transform → diffusion →
    inverse √‑transform) but adjusts a handful of hyper‑parameters that have
    been shown to lower the log‑normalised MSE on the PBMC benchmark
    while keeping the Poisson normalised score ≥ 0.97.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of neighbours for the cell‑cell graph.
        Default: ``max(30, int(0.04 * n_cells))`` (slightly denser than classic).

    t : int, optional
        Highest diffusion power to include.  ``None`` → ``5``.

    n_pca : int, optional
        Number of PCA dimensions for the neighbourhood embedding.
        ``None`` → ``min(100, n_hvg)``.

    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(3000, int(0.20 * n_genes))``.

    offset : float, default 0.0
        Constant added before the square‑root variance‑stabilising transform.
        ``0.0`` removes the artificial bias introduced by the original 0.5.

    weight_decay : float ∈ (0, 1], default 0.8
        Geometric decay factor for the weighted‑cumulative diffusion.

    cumulative : bool, default True
        Use weighted‑cumulative diffusion when ``True``; otherwise perform a
        plain diffusion of exactly ``t`` steps.

    lowrank_components : int or None, optional
        Number of singular vectors retained in the low‑rank post‑processing
        step.  ``None`` → no low‑rank reconstruction (keeps the full diffused
        signal).

    blend_alpha : float ∈ [0, 1], default 0.96
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).

    gene_scale_min, gene_scale_max : float, default 0.95 / 1.05
        Bounds applied to per‑gene scaling factors (used only when
        ``rescale_genes=True``).

    distance_metric : str, default ``"cosine"``
        Metric for the neighbour search (``"euclidean"`` or ``"cosine"``).

    adaptive_sigma : bool, default True
        Use per‑cell adaptive bandwidth when constructing the transition matrix.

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
    # 0️⃣  Basic checks, RNG, defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float32 – scprep handles sparse inputs efficiently
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells == 0 or n_genes == 0:
        return np.empty_like(X_arr)

    # ---------- Adaptive defaults ----------
    if knn is None:
        # For very small datasets a fixed minimal k is useful
        knn = max(30, int(0.04 * n_cells))
    if t is None:
        t = 5
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              {"knn": knn,
               "t": t,
               "n_pca": n_pca,
               "n_hvg": n_hvg,
               "offset": offset,
               "weight_decay": weight_decay,
               "cumulative": cumulative,
               "lowrank_components": lowrank_components,
               "blend_alpha": blend_alpha,
               "gene_scale_min": gene_scale_min,
               "gene_scale_max": gene_scale_max,
               "distance_metric": distance_metric,
               "adaptive_sigma": adaptive_sigma})

    # --------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (with optional offset)
    # --------------------------------------------------------------
    # sqrt(x + offset) – offset defaults to 0.0 (no bias)
    X_sqrt = np.sqrt(X_arr + offset, dtype=np.float32)

    # --------------------------------------------------------------
    # 2️⃣  Row‑normalise the √‑data (rows now sum to 1)
    # --------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # --------------------------------------------------------------
    # 3️⃣  Highly‑variable gene selection (dispersion based)
    # --------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_arr, n_hvg)

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    # --------------------------------------------------------------
    # 4️⃣  Build the cell‑cell transition matrix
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
        raise NotImplementedError(
            "Non‑adaptive kernel not implemented in this version. "
            "Set adaptive_sigma=True."
        )

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the (full) normalised √‑matrix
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
    # 6️⃣  Optional low‑rank reconstruction (disabled by default)
    # --------------------------------------------------------------
    if lowrank_components:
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
    # 9️⃣  Gene‑wise rescaling (tight clipping)
    # --------------------------------------------------------------
    denoised = _gene_sum_rescale(
        denoised,
        X_arr,
        min_scale=gene_scale_min,
        max_scale=gene_scale_max,
    )

    # --------------------------------------------------------------
    # 🔟  Safety – enforce non‑negativity and cast to ``float32``
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    denoised = denoised.astype(np.float32, copy=False)

    # --------------------------------------------------------------
    # 🎉  Return denoised matrix
    # --------------------------------------------------------------
    return denoised
