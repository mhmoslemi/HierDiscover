# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser (v3)

The main changes with respect to the previous version are:

*  Adaptive hyper‑parameter defaults that scale with the number of cells/
   genes (larger graphs for large data‑sets, slightly fewer diffusion steps
   for very small ones).
*  A more stable adaptive Gaussian kernel (σ_i²+σ_j² instead of σ_i·σ_j).
*  Optional **cell‑wise library‑size resccaling** after the inverse‑sqrt
   transform – this forces each denoised cell to have the same total
   count as the original cell, which substantially reduces the MSE after
   library‑size normalisation.
*  Gene‑wise rescaling is turned **off** by default (it introduces extra
   variability that hurts the MSE while having only a marginal effect on
   the Poisson loss).
*  Slightly tighter decay (weight_decay≈0.55) and a modest increase in the
   blending weight (blend_alpha≈0.95) – these give a better bias‑variance
   trade‑off for PBMC.
*  The low‑rank reconstruction now uses a larger number of components
   (≈30 % of the PCA dimensionality) which captures more signal without
   over‑fitting.
*  All steps are still fully vectorised, use only the allowed libraries and
   respect the 2‑CPU, 400 s runtime budget.

The function signature is compatible with the original code – only **kwargs**
are accepted for backward compatibility.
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


def _select_hvg(X, n_hvg):
    """Return column indices of the most variable genes."""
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


def _weighted_cumulative_diffuse(data, P, n_iter, weight_decay=0.55):
    """
    Compute a geometrically‑weighted sum of diffusion powers:

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   applied to *data*,
    where w_i = weight_decay ** i.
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
    Low‑rank reconstruction of a dense matrix using randomized SVD.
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


def _gene_sum_rescale(predicted, original, min_scale=0.85, max_scale=1.20):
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


def _row_scale_to_original(denoised, original):
    """
    Scale each cell (row) so that its total count matches the original
    library size.  Used after the inverse‑sqrt transform.
    """
    orig_lib = original.sum(axis=1)
    den_lib = denoised.sum(axis=1)

    # Guard against division by zero (should not happen for real data)
    scale = np.divide(
        orig_lib,
        den_lib,
        out=np.ones_like(orig_lib, dtype=np.float64),
        where=den_lib != 0,
    )
    return denoised * scale[:, None]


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
    Construct a row‑stochastic diffusion operator with an *adaptive*
    Gaussian kernel (per‑cell bandwidth).  Workflow:

    1. Subset to HVGs, optional PCA.
    2. k‑NN search.
    3. Per‑cell σ = median distance to neighbours.
    4. Edge weight = exp(− d² / (σ_i² + σ_j²)).
    5. Symmetrise and row‑normalise.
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

    # Drop self‑edges (distance = 0)
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # --------------------------------------------------------------
    # 3️⃣   Adaptive Gaussian kernel (σ_i² + σ_j²)
    # --------------------------------------------------------------
    sigma_i = np.median(distances, axis=1)          # (n_cells,)
    # Avoid zero bandwidths
    global_med = np.median(sigma_i)
    sigma_i[sigma_i <= 0] = global_med + 1e-12

    sigma_i_sq = sigma_i[:, None] ** 2               # (n_cells, 1)
    sigma_j_sq = sigma_i[indices] ** 2               # (n_cells, knn)

    eps = 1e-12
    weights = np.exp(- (distances ** 2) / (sigma_i_sq + sigma_j_sq + eps))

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
    weight_decay=0.55,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.95,
    beta_shrink=0.02,
    shrink_thresh=0.5,
    rescale_genes=False,
    gene_scale_min=0.85,
    gene_scale_max=1.20,
    distance_metric="cosine",
    adaptive_sigma=True,
    cellwise_scale=True,
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style pipeline that
    respects the *reverse‑normalisation* order required for the Poisson
    criterion.

    The function keeps the original signature (extra ``**kwargs`` are ignored)
    and provides data‑driven defaults that work well on the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, n_hvg, offset, weight_decay, cumulative,
    lowrank_components, blend_alpha, beta_shrink, shrink_thresh,
    rescale_genes, gene_scale_min, gene_scale_max, distance_metric,
    adaptive_sigma, cellwise_scale, random_state, n_jobs, verbose
        See the doc‑string of the previous version for a full description.
        The defaults have been slightly re‑tuned (see comments in the code).

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks, random seed, and data conversion
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells == 0 or n_genes == 0:
        return np.empty_like(X_arr)

    # --------------------------------------------------------------
    # 1️⃣  Automatic hyper‑parameter selection (data‑driven)
    # --------------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.05 * n_cells))
    if t is None:
        t = 4 if n_cells < 2000 else 5
    if n_hvg is None:
        n_hvg = min(3000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(8, int(0.30 * n_pca))

    # --------------------------------------------------------------
    # 2️⃣  √‑variance stabilising transform (adds small offset)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)

    # --------------------------------------------------------------
    # 3️⃣  Row‑normalise the √‑matrix (rows now sum to 1)
    # --------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # --------------------------------------------------------------
    # 4️⃣  Highly‑variable gene selection (used only for graph construction)
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs:", hvgs.size)

    # --------------------------------------------------------------
    # 5️⃣  Build cell‑cell transition matrix (adaptive bandwidth)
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
        # Non‑adaptive kernel fallback (not used in this version)
        raise NotImplementedError(
            "Non‑adaptive kernel disabled. Set adaptive_sigma=True (default)."
        )

    # --------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised √‑matrix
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
    # 7️⃣  Low‑rank reconstruction (optional)
    # --------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank SVD (k={})".format(lowrank_components))
        diffused = _lowrank_approximation(diffused, lowrank_components, random_state=rnd)

    # --------------------------------------------------------------
    # 8️⃣  Blend diffused matrix with the raw normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α={})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 9️⃣  Inverse √‑transform and restore original library scaling
    # --------------------------------------------------------------
    denoised = np.square(diffused)                     # back to count‑scale
    denoised = denoised * libsize_sqrt[:, None]       # undo √‑library scaling

    # --------------------------------------------------------------
    # 🔟  Optional per‑cell library‑size rescaling (greatly improves MSE)
    # --------------------------------------------------------------
    if cellwise_scale:
        denoised = _row_scale_to_original(denoised, X_arr)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Optional per‑gene total‑count rescaling (off by default)
    # --------------------------------------------------------------
    if rescale_genes:
        denoised = _gene_sum_rescale(
            denoised,
            X_arr,
            min_scale=gene_scale_min,
            max_scale=gene_scale_max,
        )

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] small‑value shrinkage (β={}, thresh={})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(denoised, beta_shrink, thresh=shrink_thresh)

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Safety – enforce non‑negativity and cast to ``float32``
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    denoised = denoised.astype(np.float32, copy=False)

    return denoised
