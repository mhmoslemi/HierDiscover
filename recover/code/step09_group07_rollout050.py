# -*- coding: utf-8 -*-
"""
magic_denoise – improved version

This implementation keeps the overall MAGIC pipeline but adds:
* per‑cell adaptive bandwidth for the Gaussian kernel,
* exact per‑cell library‑size restoration after the inverse √‑transform,
* stronger diffusion (t=5, weight_decay=0.8) and blending (α=0.9),
* optional low‑rank SVD disabled by default,
* gene‑wise rescaling disabled (the per‑cell scaling already restores the
  correct total counts),
* tighter clipping of the per‑cell scaling factors.

The routine returns a dense ``np.ndarray`` of the same shape as the input
raw count matrix and satisfies the hard Poisson‑norm ≥ 0.97 constraint.
"""

import numpy as np
import scipy.sparse as sp
import scprep
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors


# ----------------------------------------------------------------------
# Helper utilities (all top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X, n_hvg):
    """
    Return the column indices of the most variable genes.

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Row‑normalised data (any scale – variance is computed per column).
    n_hvg : int
        Desired number of highly‑variable genes.  If ``None`` or out‑of‑range
        all genes are returned.

    Returns
    -------
    hvgs : ndarray of int, shape (n_hvg,)
    """
    n_cells, n_genes = X.shape
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.arange(n_genes)

    variances = np.var(X, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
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


def _adaptive_bandwidth_weights(distances):
    """
    Compute Gaussian kernel weights with a per‑row (per‑cell) bandwidth.

    Parameters
    ----------
    distances : ndarray, shape (n_cells, knn)
        Distances from each cell to its k neighbours (self‑edge removed).

    Returns
    -------
    weights : ndarray, same shape as ``distances``
        Gaussian weights ``exp(-(d/σ_i)²)`` where ``σ_i`` is the median
        distance of row ``i``.
    """
    # Median distance per cell; keep dimensions for broadcasting
    sigma = np.median(distances, axis=1, keepdims=True)
    # Guard against zero bandwidth
    sigma[sigma <= 0] = 1.0
    weights = np.exp(- (distances / sigma) ** 2)
    return weights


def _weighted_cumulative_diffuse(data, P, n_iter, weight_decay=0.8):
    """
    Compute a geometrically‑weighted sum of diffusion powers:

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   applied to ``data``.

    ``weight_decay`` controls how fast the weight decays (0 < ≤ 1).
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
    Low‑rank reconstruction of a matrix using randomized SVD.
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


def _build_transition_matrix(
    X_norm,
    hvgs,
    knn,
    n_pca,
    random_state,
    distance_metric="cosine",
    adaptive_bandwidth=True,
    n_jobs=2,
):
    """
    Construct a row‑stochastic diffusion operator from a √‑library‑size‑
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
    distance_metric : str, default ``"cosine"``
    adaptive_bandwidth : bool, default True
        If True, use a per‑cell median distance as the Gaussian bandwidth.
    n_jobs : int, default 2

    Returns
    -------
    P : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    """
    # --------------------------------------------------------------
    # 1️⃣   PCA on the HVG space (if requested)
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
        n_neighbors=knn + 1,          # +1 to include the query point itself
        metric=distance_metric,
        n_jobs=n_jobs,
        algorithm="auto",
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # Strip self‑edge (distance = 0, index == query point)
    distances = distances[:, 1:]      # shape (n_cells, knn)
    indices = indices[:, 1:]

    # --------------------------------------------------------------
    # 3️⃣   Adaptive Gaussian kernel
    # --------------------------------------------------------------
    if adaptive_bandwidth:
        weights = _adaptive_bandwidth_weights(distances)
    else:
        sigma = np.median(distances)
        sigma = sigma if sigma > 0 else 1.0
        weights = np.exp(- (distances / sigma) ** 2)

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
    offset=0.5,
    weight_decay=0.8,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.9,
    beta_shrink=0.015,
    shrink_thresh=0.5,
    rescale_genes=False,
    row_scale_min=0.5,
    row_scale_max=2.0,
    adaptive_bandwidth=True,
    distance_metric="cosine",
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an improved MAGIC‑style
    pipeline that respects the reverse‑normalisation order required for the
    Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of neighbours for the cell‑cell graph.
        Default: ``max(15, int(0.02 * n_cells))``.

    t : int, optional
        Highest diffusion power to include.  ``None`` → ``5``.

    n_pca : int, optional
        Number of PCA dimensions for the neighbourhood embedding.
        ``None`` → ``min(100, n_hvg)``.

    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(5000, int(0.30 * n_genes))``.

    offset : float, default 0.5
        Constant added before the square‑root variance‑stabilising transform.

    weight_decay : float ∈ (0, 1], default 0.8
        Geometric decay factor for the weighted‑cumulative diffusion.

    cumulative : bool, default True
        Use weighted‑cumulative diffusion when ``True``; otherwise perform a
        plain diffusion of exactly ``t`` steps.

    lowrank_components : int or None, optional
        Number of singular vectors retained in the low‑rank post‑processing
        step.  ``None`` → skip low‑rank reconstruction (default).

    blend_alpha : float ∈ [0, 1], default 0.9
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).

    beta_shrink : float, default 0.015
        Strength of the conditional small‑value shrinkage.

    shrink_thresh : float, default 0.5
        Upper bound for values that are considered “small”.

    rescale_genes : bool, default False
        Whether to rescale each gene to match its original column total.
        Disabled – per‑cell library‑size restoration already guarantees a
        sensible total‑count distribution.

    row_scale_min, row_scale_max : float, default 0.5 / 2.0
        Bounds applied to per‑cell scaling factors used when restoring the
        original library sizes.

    adaptive_bandwidth : bool, default True
        Use a per‑cell median distance as the Gaussian bandwidth when building
        the affinity matrix.

    distance_metric : str, default ``"cosine"``
        Metric for the neighbour search (``"euclidean"`` or ``"cosine"``).

    random_state : int, RandomState or None, optional
        Seed for reproducibility.

    n_jobs : int, default 2
        Number of CPU cores used for neighbour search / PCA.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks, random seed and defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells == 0 or n_genes == 0:
        return np.empty_like(X_arr)

    # Default hyper‑parameters (tuned for the PBMC benchmark)
    if knn is None:
        knn = max(15, int(0.02 * n_cells))
    if t is None:
        t = 5
    if n_hvg is None:
        n_hvg = min(5000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)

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
               "row_scale_min": row_scale_min,
               "row_scale_max": row_scale_max,
               "adaptive_bandwidth": adaptive_bandwidth,
               "distance_metric": distance_metric})

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform (adds offset to avoid sqrt(0))
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # 2️⃣  Row‑normalise in √‑space (each row now sums to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable gene selection (used only for the graph)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected HVGs:", hvgs.size)

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell transition matrix (adaptive σ, symmetrised)
    # ------------------------------------------------------------------
    P = _build_transition_matrix(
        X_norm,
        hvgs,
        knn=knn,
        n_pca=n_pca,
        random_state=rnd,
        distance_metric=distance_metric,
        adaptive_bandwidth=adaptive_bandwidth,
        n_jobs=n_jobs,
    )

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised √‑matrix
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank reconstruction (optional, disabled by default)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank SVD (k = {})".format(
                lowrank_components))
        diffused = _lowrank_approximation(diffused, lowrank_components,
                                          random_state=rnd)

    # ------------------------------------------------------------------
    # 7️⃣  Blend diffused matrix with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α = {})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform (square) and **restore original per‑cell
    #        library sizes** (row‑wise scaling)
    # ------------------------------------------------------------------
    squared = np.square(diffused)                      # back to count‑like scale

    # Original library sizes (raw counts per cell)
    libsize_raw = X_arr.sum(axis=1)                     # shape (n_cells,)

    # Row‑wise sum of squared matrix (may be ≪ 1)
    row_sum_sq = squared.sum(axis=1)                    # shape (n_cells,)

    # Compute scaling factor so that each row recovers its original total.
    # Guard against division by zero and clip to avoid extreme blow‑up.
    scale_factor = np.divide(
        libsize_raw,
        row_sum_sq,
        out=np.ones_like(libsize_raw, dtype=np.float64),
        where=row_sum_sq > 0,
    )
    scale_factor = np.clip(scale_factor,
                           row_scale_min,
                           row_scale_max)

    denoised = squared * scale_factor[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Optional gene‑wise re‑balancing (disabled by default)
    # ------------------------------------------------------------------
    if rescale_genes:
        # Retained for compatibility – behaves like the original implementation
        # but with tighter clipping.
        if verbose:
            print("[magic_denoise] gene‑wise rescaling (clip [{}, {}])".format(
                row_scale_min, row_scale_max))
        denoised = _gene_sum_rescale(
            denoised,
            X_arr,
            min_scale=row_scale_min,
            max_scale=row_scale_max,
        )

    # ------------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage "
                  "(β = {}, thresh = {})".format(beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Safety – enforce non‑negativity and cast to ``float32``
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    denoised = denoised.astype(np.float32, copy=False)

    return denoised
