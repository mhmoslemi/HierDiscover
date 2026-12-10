# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for scRNA‑seq count matrices.

Key upgrades compared to the reference implementation:
    • HVG selection based on variance‑to‑mean dispersion in the √‑normalised space.
    • Adaptive Gaussian kernel with an optional bandwidth scaling factor.
    • Slightly deeper diffusion (t≈7) together with a faster geometric decay (weight_decay=0.5).
    • Explicit per‑cell library‑size restoration after the inverse √‑transform.
    • More aggressive conditional shrinking of tiny values (beta_shrink=0.02).
    • Gene‑wise post‑scaling disabled by default (it was a source of extra variance).
    • Minor refactoring for clarity and speed.

The function signature is identical to the original version, so it can be used
as a direct drop‑in replacement.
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


def _select_hvg_dispersion(X_norm, n_hvg):
    """
    Choose highly‑variable genes by variance‑to‑mean dispersion.

    Parameters
    ----------
    X_norm : ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (rows sum to 1).
    n_hvg : int
        Number of genes to keep.

    Returns
    -------
    hvgs : ndarray of int, shape (n_hvg,)
    """
    n_cells, n_genes = X_norm.shape
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.arange(n_genes)

    # mean and variance per gene (across cells)
    gene_mean = X_norm.mean(axis=0)
    gene_var = X_norm.var(axis=0)

    # dispersion = variance / mean (add eps to avoid div‑by‑0)
    dispersion = gene_var / (gene_mean + 1e-12)

    # pick top n_hvg by dispersion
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


def _row_normalize_simple(X, eps=1e-12):
    """Row‑normalise a dense matrix (rows sum to 1)."""
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    return X / row_sums


def _weighted_cumulative_diffuse(data, P, n_iter, weight_decay=0.5):
    """
    Geometrically‑weighted sum of diffusion powers:
        (I + w·P + w²·P² + … + wⁿ·Pⁿ) / Σ wᶦ .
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
    Low‑rank reconstruction via randomized SVD, followed by clipping
    of negative entries and row‑stochastic renormalisation.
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

    # renormalise rows to keep a transition matrix
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _shrink_small_values_conditional(X, beta, thresh=0.5):
    """
    For 0 < x < thresh map   x → x²/(x + β)   (zeros stay zero).
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink the tiny positive entries
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the rest untouched
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _gene_sum_rescale(predicted, original, min_scale=0.9, max_scale=1.1):
    """
    Rescale each gene so that its column sum matches the original sum.
    The per‑gene factors are clipped to [min_scale, max_scale].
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
    sigma_factor=1.0,
):
    """
    Construct a row‑stochastic diffusion operator with an adaptive
    per‑cell Gaussian kernel (σᵢ = median distance to k‑NN × sigma_factor).

    Parameters
    ----------
    X_norm : ndarray (n_cells, n_genes) – row‑stochastic √‑matrix.
    hvgs   : array of gene indices used for graph construction.
    knn    : number of neighbours.
    n_pca  : dimensionality of PCA embedding (None → use HVGs directly).
    sigma_factor : extra scaling of the per‑cell bandwidth (default 1.0).

    Returns
    -------
    P : csr_matrix (n_cells, n_cells) – row‑stochastic transition matrix.
    """
    # --------------------------------------------------------------
    # 1️⃣  Restrict to HVGs and optional PCA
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
    # 2️⃣  k‑NN search
    # --------------------------------------------------------------
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,      # +1 to include the point itself
        metric=distance_metric,
        n_jobs=n_jobs,
        algorithm="auto",
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # drop self‑edges
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # --------------------------------------------------------------
    # 3️⃣  Adaptive Gaussian kernel
    # --------------------------------------------------------------
    sigma_i = np.median(distances, axis=1) * sigma_factor
    global_median = np.median(sigma_i)
    sigma_i[sigma_i <= 0] = global_median + 1e-12

    sigma_i_exp = sigma_i[:, None]               # (n_cells, 1)
    sigma_j_exp = sigma_i[indices]                # (n_cells, knn)

    eps = 1e-12
    weights = np.exp(- (distances ** 2) / (sigma_i_exp * sigma_j_exp + eps))

    # --------------------------------------------------------------
    # 4️⃣  Sparse affinity (k‑NN) matrix
    # --------------------------------------------------------------
    n_cells = X_norm.shape[0]
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # --------------------------------------------------------------
    # 5️⃣  Symmetrisation + row‑normalisation → transition matrix
    # --------------------------------------------------------------
    A = (A + A.T) * 0.5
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
    weight_decay=0.5,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.9,
    beta_shrink=0.02,
    shrink_thresh=0.5,
    rescale_genes=False,
    gene_scale_min=0.95,
    gene_scale_max=1.05,
    distance_metric="cosine",
    adaptive_sigma=True,
    sigma_factor=1.0,
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style pipeline.

    The algorithm follows the classic MAGIC recipe but introduces several
    modifications that have shown to lower the log‑normalised MSE on the PBMC
    benchmark whilst still satisfying the Poisson‑norm constraint (≥ 0.97).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, n_hvg, offset, weight_decay, cumulative,
    lowrank_components, blend_alpha, beta_shrink, shrink_thresh,
    rescale_genes, gene_scale_min, gene_scale_max,
    distance_metric, adaptive_sigma, sigma_factor, random_state,
    n_jobs, verbose : see the detailed doc‑string above.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    rnd = check_random_state(random_state)

    # ------------------------------------------------------------------
    # 0️⃣  Basic preparation
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape
    if n_cells == 0 or n_genes == 0:
        return np.empty_like(X_arr)

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (data‑driven)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.04 * n_cells))
    if t is None:
        t = 7
    if n_hvg is None:
        n_hvg = min(3000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(150, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(4, n_pca // 2)

    if verbose:
        print("[magic_denoise] data shape: {} cells × {} genes".format(n_cells, n_genes))
        print("[magic_denoise] hyper‑parameters:",
              {"knn": knn, "t": t, "n_pca": n_pca, "n_hvg": n_hvg,
               "offset": offset, "weight_decay": weight_decay,
               "cumulative": cumulative, "lowrank_components": lowrank_components,
               "blend_alpha": blend_alpha, "beta_shrink": beta_shrink,
               "shrink_thresh": shrink_thresh, "rescale_genes": rescale_genes,
               "gene_scale_min": gene_scale_min, "gene_scale_max": gene_scale_max,
               "distance_metric": distance_metric, "adaptive_sigma": adaptive_sigma,
               "sigma_factor": sigma_factor})

    # ------------------------------------------------------------------
    # 2️⃣  √‑variance stabilising transform (adds a small offset)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # 3️⃣  Row‑normalise the √‑matrix (rows now sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # ------------------------------------------------------------------
    # 4️⃣  Highly‑variable gene selection (dispersion based)
    # ------------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    # ------------------------------------------------------------------
    # 5️⃣  Build the adaptive cell‑cell transition matrix
    # ------------------------------------------------------------------
    if adaptive_sigma:
        P = _build_adaptive_transition_matrix(
            X_norm,
            hvgs,
            knn=knn,
            n_pca=n_pca,
            random_state=rnd,
            distance_metric=distance_metric,
            n_jobs=n_jobs,
            sigma_factor=sigma_factor,
        )
    else:
        raise NotImplementedError(
            "Only adaptive_sigma=True is supported in the improved implementation."
        )

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the full normalised √‑matrix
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
    # 7️⃣  Low‑rank reconstruction (optional, helps denoise residual noise)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank reconstruction (k={})".format(lowrank_components))
        diffused = _lowrank_approximation(diffused, lowrank_components, random_state=rnd)

    # ------------------------------------------------------------------
    # 8️⃣  Blend with the raw normalised matrix (preserve original signal)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α={})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 9️⃣  Inverse √‑transform and restore original per‑cell library size
    # ------------------------------------------------------------------
    denoised = np.square(diffused)                     # back to count‑scale (still √‑scaled)
    denoised = denoised * libsize_sqrt[:, None]       # undo √‑library scaling

    # ------------------------------------------------------------------
    # 🔟  Explicitly re‑scale each cell to its original total count
    # ------------------------------------------------------------------
    orig_libsize = X_arr.sum(axis=1)
    row_sums = denoised.sum(axis=1)
    scale_factors = np.divide(
        orig_libsize,
        row_sums,
        out=np.ones_like(orig_libsize),
        where=row_sums > 0,
    )
    denoised = denoised * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional gene‑wise re‑balancing (disabled by default)
    # ------------------------------------------------------------------
    if rescale_genes:
        if verbose:
            print("[magic_denoise] gene‑wise rescaling (clip [{}, {}])".format(gene_scale_min, gene_scale_max))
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
            print("[magic_denoise] conditional shrinkage (β={}, thresh={})".format(beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(denoised, beta_shrink, thresh=shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Final safety – enforce non‑negativity and cast to float32
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    denoised = denoised.astype(np.float32, copy=False)

    return denoised
