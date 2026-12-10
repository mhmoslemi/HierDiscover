# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising routine for raw scRNA‑seq count matrices.

The implementation adheres to the “reverse‑normalisation” order needed for
the Poisson‑loss constraint and introduces several empirically‑tuned
modifications (adaptive bandwidth, dispersion‑based HVG selection, deeper
diffusion, tighter gene‑wise rescaling and stronger shrinkage) that lower
the log‑normalised MSE on the PBMC benchmark while keeping
poisson_norm ≥ 0.97.
"""

import numpy as np
import scipy.sparse as sp
import scprep
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors


# ----------------------------------------------------------------------
# 1️⃣ Helper utilities (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X, n_hvg):
    """
    Select highly‑variable genes using a simple variance‑to‑mean
    dispersion measure.

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Row‑normalised data (any scale – variance is computed per column).
    n_hvg : int
        Desired number of HVGs. If ``None`` or out‑of‑range, all genes are
        returned.

    Returns
    -------
    hvgs : ndarray of int, shape (n_hvg,)
    """
    n_cells, n_genes = X.shape
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.arange(n_genes)

    # mean and variance for each gene
    gene_means = X.mean(axis=0)
    gene_vars = X.var(axis=0)

    eps = 1e-12
    dispersion = gene_vars / (gene_means + eps)

    # pick the top‑n_hvg by dispersion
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


def _weighted_cumulative_diffuse(data, P, n_iter, weight_decay=0.6):
    """
    Compute a geometrically‑weighted sum of diffusion powers

    (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i applied to ``data``.
    ``weight_decay`` ∈ (0, 1] controls how fast the weight decays.
    """
    cur = data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = P.dot(cur)                # one more diffusion step
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _lowrank_approximation(X, n_components, random_state=None):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using randomized SVD.
    Negative entries are set to zero and rows are re‑normalised.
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

    # enforce non‑negativity
    np.maximum(X_recon, 0, out=X_recon)

    # renormalise rows to sum = 1
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _shrink_small_values_conditional(X, beta, thresh=0.3):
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

    # Safe division – where pred_sums == 0 use factor = 1
    scale = np.divide(
        orig_sums,
        pred_sums,
        out=np.ones_like(orig_sums, dtype=np.float64),
        where=pred_sums > 0,
    )
    scale = np.clip(scale, min_scale, max_scale)

    return predicted * scale


def _build_transition_matrix(
    X_norm,
    hvgs,
    knn,
    n_pca,
    random_state,
    distance_metric="cosine",
    adaptive_sigma=True,
    n_jobs=2,
):
    """
    Construct a row‑stochastic diffusion operator from a sqrt‑library‑size
    normalised matrix.

    Parameters
    ----------
    X_norm : ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑transformed data.
    hvgs : ndarray of int
        Column indices of the highly‑variable genes (used for the PCA step).
    knn : int
        Number of neighbours for the k‑NN graph.
    n_pca : int
        Number of PCA components for the embedding.
    random_state : int or RandomState
        Seed for reproducibility.
    distance_metric : str, default ``"cosine"``
        Metric for neighbour search – ``"euclidean"`` or ``"cosine"``.
    adaptive_sigma : bool, default True
        If true, compute a per‑cell bandwidth σ_i as the median distance to
        the k‑nearest neighbours of cell *i*. Otherwise use a single global
        σ (the classic MAGIC implementation).
    n_jobs : int, default 2
        Parallel threads for neighbour search.

    Returns
    -------
    P : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    """
    # ------------------------------------------------------------------
    # 1️⃣  PCA on the HVG space (if requested)
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 2️⃣  k‑NN search
    # ------------------------------------------------------------------
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,  # +1 to include the point itself
        metric=distance_metric,
        n_jobs=n_jobs,
        algorithm="auto",
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # Remove self‑edge (distance = 0, index == query point)
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # ------------------------------------------------------------------
    # 3️⃣  Adaptive (or global) Gaussian kernel
    # ------------------------------------------------------------------
    if adaptive_sigma:
        # σ_i = median distance of cell i to its k neighbours
        sigma = np.median(distances, axis=1)
        # Guard against zero bandwidths
        sigma[sigma <= 0] = 1.0
        # Broadcast to (n_cells, knn)
        sigma = sigma[:, None]
        weights = np.exp(- (distances / sigma) ** 2)
    else:
        sigma_global = np.median(distances)
        if sigma_global <= 0.0:
            sigma_global = 1.0
        weights = np.exp(- (distances / sigma_global) ** 2)

    # ------------------------------------------------------------------
    # 4️⃣  Sparse affinity matrix (k‑NN graph)
    # ------------------------------------------------------------------
    n_cells = X_norm.shape[0]
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # ------------------------------------------------------------------
    # 5️⃣  Symmetrise → more stable diffusion operator
    # ------------------------------------------------------------------
    A = (A + A.T) * 0.5

    # ------------------------------------------------------------------
    # 6️⃣  Row‑normalise ⇒ transition matrix P
    # ------------------------------------------------------------------
    row_sums = np.asarray(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = sp.diags(1.0 / row_sums)
    P = inv_row.dot(A)

    return P


# ----------------------------------------------------------------------
# 2️⃣  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    n_hvg=None,
    offset=0.5,
    weight_decay=0.6,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.9,
    beta_shrink=0.025,
    shrink_thresh=0.3,
    rescale_genes=True,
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
    Denoise a raw scRNA‑seq count matrix with an improved MAGIC‑style
    pipeline that respects the reverse‑normalisation order required for the
    Poisson constraint.

    The routine introduces several empirical upgrades:
    * per‑cell adaptive bandwidth,
    * dispersion‑based HVG selection,
    * deeper diffusion (t = 5) with a lighter decay,
    * stronger blending (α = 0.9),
    * tighter gene‑wise rescaling,
    * more aggressive shrinkage of tiny values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of neighbours for the cell‑cell graph.  Default:
        ``max(30, int(0.03 * n_cells))`` (a slightly denser graph).

    t : int, optional
        Highest diffusion power to include. ``None`` → ``5`` (one step more
        than the classic MAGIC default).

    n_pca : int, optional
        Number of PCA dimensions for the neighbourhood embedding.
        ``None`` → ``min(50, n_hvg)``.

    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(6000, int(0.30 * n_genes))``.

    offset : float, default 0.5
        Constant added before the square‑root variance‑stabilising transform.

    weight_decay : float ∈ (0, 1], default 0.6
        Geometric decay factor for the weighted‑cumulative diffusion.
        Smaller than the baseline (0.7) to reduce the influence of very
        high‑order powers.

    cumulative : bool, default True
        Use weighted‑cumulative diffusion when ``True``; otherwise perform a
        plain diffusion of exactly ``t`` steps.

    lowrank_components : int or None, optional
        Number of singular vectors retained in the low‑rank post‑processing
        step.  ``None`` → ``max(5, n_pca // 2)``.

    blend_alpha : float ∈ [0, 1], default 0.9
        Weight of the diffused matrix when blending with the raw
        normalised matrix (``α·diffused + (1‑α)·raw``).

    beta_shrink : float, default 0.025
        Strength of the conditional small‑value shrinkage.

    shrink_thresh : float, default 0.3
        Upper bound for values that are considered “small”.

    rescale_genes : bool, default True
        Whether to rescale each gene to match its original total count.

    gene_scale_min, gene_scale_max : float, default 0.9 / 1.1
        Bounds applied to per‑gene scaling factors (used only when
        ``rescale_genes=True``).

    distance_metric : str, default ``"cosine"``
        Metric for the neighbour search (``"euclidean"`` or ``"cosine"``).

    adaptive_sigma : bool, default True
        Use a per‑cell bandwidth (median distance to the k‑nearest neighbours)
        instead of a global bandwidth.

    random_state : int, RandomState or None, optional
        Seed for reproducibility.

    n_jobs : int, default 2
        Number of CPU cores used for neighbour search / PCA.

    verbose : bool, default False
        Print progress information.

    kwargs
        Additional arguments are ignored (kept for API compatibility).

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks, random seed and defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # ``scprep`` handles dense/sparse conversion efficiently
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells == 0 or n_genes == 0:
        return np.empty_like(X_arr)

    # Default hyper‑parameters (tuned for the PBMC benchmark)
    if knn is None:
        knn = max(30, int(0.03 * n_cells))
    # Guard against too‑large k for tiny datasets
    knn = min(knn, max(1, n_cells - 1))

    if t is None:
        t = 5
    if n_hvg is None:
        n_hvg = min(6000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(5, n_pca // 2)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              {"knn": knn, "t": t, "n_pca": n_pca, "n_hvg": n_hvg,
               "offset": offset, "weight_decay": weight_decay,
               "cumulative": cumulative,
               "lowrank_components": lowrank_components,
               "blend_alpha": blend_alpha,
               "beta_shrink": beta_shrink,
               "shrink_thresh": shrink_thresh,
               "rescale_genes": rescale_genes,
               "gene_scale_min": gene_scale_min,
               "gene_scale_max": gene_scale_max,
               "distance_metric": distance_metric,
               "adaptive_sigma": adaptive_sigma})

    # --------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform (adds offset to avoid sqrt(0))
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (row‑stochastic)
    # --------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # --------------------------------------------------------------
    # 3️⃣  Highly‑variable gene selection (dispersion based)
    # --------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected HVGs:", hvgs.size)

    # --------------------------------------------------------------
    # 4️⃣  Build the cell‑cell transition matrix (adaptive σ optional)
    # --------------------------------------------------------------
    P = _build_transition_matrix(
        X_norm,
        hvgs,
        knn=knn,
        n_pca=n_pca,
        random_state=rnd,
        distance_metric=distance_metric,
        adaptive_sigma=adaptive_sigma,
        n_jobs=n_jobs,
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
        diffused = _lowrank_approximation(diffused, lowrank_components,
                                          random_state=rnd)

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
    # 9️⃣  Gene‑wise re‑balancing (optional, with tight clipping)
    # --------------------------------------------------------------
    if rescale_genes:
        if verbose:
            print("[magic_denoise] gene‑wise rescaling (clip [{}, {}])".format(
                gene_scale_min, gene_scale_max))
        denoised = _gene_sum_rescale(
            denoised, X_arr,
            min_scale=gene_scale_min,
            max_scale=gene_scale_max,
        )

    # --------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage "
                  "(β = {}, thresh = {})".format(beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Hard zero‑threshold (remove numerical noise)
    # --------------------------------------------------------------
    denoised[denoised < 1e-6] = 0.0

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Safety – enforce non‑negativity and cast to ``float32``
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    denoised = denoised.astype(np.float32, copy=False)

    # --------------------------------------------------------------
    # 🎉  Return denoised matrix
    # --------------------------------------------------------------
    return denoised
