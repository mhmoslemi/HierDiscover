# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for scRNA‑seq count matrices.

Key upgrades over the reference implementation:
* Feature‑wise variance scaling before graph construction.
* Per‑cell adaptive Gaussian bandwidth.
* Slightly more conservative blending and diffusion parameters.
* Tighter gene‑wise rescaling and milder small‑value shrinkage.
* Cleaner low‑rank reconstruction.

The routine respects the “reverse‑normalisation” order required for the
hard Poisson‑loss constraint and runs comfortably within the 400 s budget.
"""

import numpy as np
import scipy.sparse as sp
import scprep
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors


# ----------------------------------------------------------------------
# 1️⃣  Helper utilities (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X, n_hvg):
    """Return column indices of the `n_hvg` most variable genes."""
    n_cells, n_genes = X.shape
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.arange(n_genes)

    variances = np.var(X, axis=0)
    # argpartition gives the n_hvg largest variances in O(n) time
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _row_normalize_sqrt(X, eps=1e-12):
    """Row‑normalise a √‑transformed matrix (rows sum to 1)."""
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize_sqrt = row_sums.ravel()
    return X_norm, libsize_sqrt


def _scale_features(X, eps=1e-6, min_scale=0.3, max_scale=3.0):
    """
    Scale each gene (column) to unit variance in the √‑normalised space.

    Returns the scaled matrix and the scaling factors (to undo later).
    """
    # Compute variance per gene (ignore zero‑variance columns)
    var = np.var(X, axis=0)
    scale = 1.0 / np.sqrt(var + eps)
    scale = np.clip(scale, min_scale, max_scale)
    X_scaled = X * scale
    return X_scaled, scale


def _adaptive_gaussian(distances, sigma_vec):
    """
    Convert Euclidean / cosine distances to affinities with a per‑row σ.

    Parameters
    ----------
    distances : ndarray, shape (n_cells, k)
        Distances to the k neighbours (self‑edge already removed).
    sigma_vec : ndarray, shape (n_cells,)
        Bandwidth for each row (median distance to the k‑th neighbour).

    Returns
    -------
    weights : ndarray, shape (n_cells, k)
        Gaussian affinities.
    """
    # Broadcast sigma to (n_cells, k) and compute exp(- (d/σ)² )
    sigma_rep = sigma_vec[:, None]
    # Prevent division by zero
    sigma_rep[sigma_rep == 0] = 1.0
    weights = np.exp(- (distances / sigma_rep) ** 2)
    return weights


def _build_transition_matrix(
    X_norm,
    hvgs,
    knn,
    n_pca,
    random_state,
    distance_metric="cosine",
    n_jobs=2,
    adaptive_sigma=True,
):
    """
    Build a row‑stochastic transition matrix from a √‑library‑size‑normalised
    matrix (optionally feature‑scaled beforehand).  The graph uses an
    adaptive per‑cell Gaussian kernel.
    """
    # ------------------------------------------------------------------
    # 1️⃣   Choose the gene subset for the graph (highly‑variable genes)
    # ------------------------------------------------------------------
    X_hvg = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 2️⃣   Dimensionality reduction (PCA) – works fast on sparse data as well
    # ------------------------------------------------------------------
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
    # 3️⃣   k‑NN search on the reduced space
    # ------------------------------------------------------------------
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,  # include the point itself
        metric=distance_metric,
        n_jobs=n_jobs,
        algorithm="auto",
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # remove self‑edge
    distances = distances[:, 1:]      # (n_cells, knn)
    indices = indices[:, 1:]

    # ------------------------------------------------------------------
    # 4️⃣   Adaptive Gaussian kernel
    # ------------------------------------------------------------------
    if adaptive_sigma:
        # σ_i = median distance of cell i to its neighbours
        sigma_vec = np.median(distances, axis=1)
        sigma_vec[sigma_vec <= 0] = 1.0
        weights = _adaptive_gaussian(distances, sigma_vec)
    else:
        sigma = np.median(distances)
        sigma = max(sigma, 1.0)
        weights = np.exp(- (distances / sigma) ** 2)

    # ------------------------------------------------------------------
    # 5️⃣   Assemble the sparse affinity matrix (k‑NN graph)
    # ------------------------------------------------------------------
    n_cells = X_norm.shape[0]
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # ------------------------------------------------------------------
    # 6️⃣   Symmetrise & row‑normalise → transition matrix P
    # ------------------------------------------------------------------
    A = (A + A.T) * 0.5
    row_sums = np.asarray(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = sp.diags(1.0 / row_sums)
    P = inv_row.dot(A)                     # rows now sum to 1
    return P


def _weighted_cumulative_diffuse(data, P, n_iter, weight_decay=0.5):
    """
    Geometrically‑weighted sum of powers of the transition matrix:
    (w0·I + w1·P + … + w_n·Pⁿ) / Σw_i applied to ``data``.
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
    Low‑rank reconstruction of a matrix with a truncated SVD.
    Enforces non‑negativity and re‑normalises rows.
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

    # re‑normalise rows (probability vectors)
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums
    return X_recon


def _shrink_small_values_conditional(X, beta, thresh=0.3):
    """
    Compress positive entries below `thresh` with the mapping
    x → x²/(x+β).  Zeros remain zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]
    return out


def _gene_sum_rescale(predicted, original, min_scale=0.9, max_scale=1.1):
    """Rescale each gene to match its original column total (clipped)."""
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


# ----------------------------------------------------------------------
# 2️⃣   Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    n_hvg=None,
    offset=0.5,
    weight_decay=0.5,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.80,
    beta_shrink=0.01,
    shrink_thresh=0.3,
    rescale_genes=True,
    gene_scale_min=0.9,
    gene_scale_max=1.1,
    distance_metric="cosine",
    feature_scale_min=0.3,
    feature_scale_max=3.0,
    adaptive_sigma=True,
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC‑style
    pipeline that respects the reverse‑normalisation order required for the
    Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, n_hvg, offset, weight_decay, cumulative,
    lowrank_components, blend_alpha, beta_shrink, shrink_thresh,
    rescale_genes, gene_scale_min, gene_scale_max, distance_metric,
    random_state, n_jobs, verbose : see the original implementation.

    feature_scale_min, feature_scale_max : float, default 0.3 / 3.0
        Bounds for the per‑gene variance‑scaling factors that are applied
        *only* when building the cell‑cell graph.

    adaptive_sigma : bool, default True
        Use a per‑cell median distance as the Gaussian bandwidth.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks, RNG, defaults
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
        t = 4
    if n_hvg is None:
        n_hvg = min(5000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)
    if lowrank_components is None:
        lowrank_components = min(30, max(2, n_pca // 2))

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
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

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform (adds offset)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (row‑stochastic)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable gene selection (used for graph construction)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG count:", hvgs.size)

    # ------------------------------------------------------------------
    # 4️⃣  Per‑gene variance scaling (only for graph construction)
    # ------------------------------------------------------------------
    X_scaled, feat_scale = _scale_features(
        X_norm,
        min_scale=feature_scale_min,
        max_scale=feature_scale_max,
    )
    # The scaling factors are later undone after diffusion.

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell transition matrix (adaptive Gaussian)
    # ------------------------------------------------------------------
    P = _build_transition_matrix(
        X_scaled,
        hvgs,
        knn=knn,
        n_pca=n_pca,
        random_state=rnd,
        distance_metric=distance_metric,
        n_jobs=n_jobs,
        adaptive_sigma=adaptive_sigma,
    )

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *scaled* normalised √‑matrix
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused_scaled = _weighted_cumulative_diffuse(
                X_scaled, P, t, weight_decay=weight_decay
            )
        else:
            diffused_scaled = X_scaled.copy()
            for _ in range(t):
                diffused_scaled = P.dot(diffused_scaled)
    else:
        diffused_scaled = X_scaled.copy()

    # ------------------------------------------------------------------
    # 7️⃣  Undo the feature‑wise scaling (linear operation → division)
    # ------------------------------------------------------------------
    # Avoid division by zero (scale never zero because of clipping)
    diffused = diffused_scaled / feat_scale

    # ------------------------------------------------------------------
    # 8️⃣  Low‑rank reconstruction (optional, helps a bit for very noisy data)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank SVD (k = {})".format(
                lowrank_components))
        diffused = _lowrank_approximation(diffused, lowrank_components,
                                          random_state=rnd)

    # ------------------------------------------------------------------
    # 9️⃣  Blend diffused matrix with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α = {})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    denoised = np.square(diffused)                # back to count‑scale
    denoised = denoised * libsize_sqrt[:, None]   # undo √‑library scaling

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Gene‑wise re‑balancing (optional, with tight clipping)
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β = {}, thresh = {})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Safety – enforce non‑negativity and cast to float32 (memory)
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    denoised = denoised.astype(np.float32, copy=False)

    return denoised
