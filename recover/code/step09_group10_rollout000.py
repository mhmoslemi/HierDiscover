# -*- coding: utf-8 -*-
"""
Enhanced MAGIC‑style denoising for scRNA‑seq count matrices.
Key improvements over the reference implementation:

*   Correct inverse √‑transform (multiply by original √‑library size *before*
    squaring and subtracting the offset).
*   Adaptive, self‑tuning Gaussian kernel for the cell‑cell graph
    (σ_i obtained per‑cell from neighbour distances).
*   Default weight_decay = 0.8 (more weight on higher‑order diffusion).
*   Slightly different default hyper‑parameters that work well for the PBMC
    benchmark while still satisfying the Poisson‑norm constraint.
"""

import numpy as np
import scipy.sparse as sp
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
import scprep

# ----------------------------------------------------------------------
# Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X, n_hvg):
    """Select `n_hvg` most variable genes (column‑wise variance)."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X.shape[1]:
        return np.arange(X.shape[1])
    variances = np.var(X, axis=0)
    # argpartition returns the indices of the largest variances (unsorted)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _row_normalize_sqrt(X, eps=1e-12):
    """
    Row‑normalise a √‑transformed matrix.

    Returns
    -------
    X_norm : ndarray (rows sum to 1)
    libsize : ndarray (original row sums before normalisation)
    """
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize = row_sums.ravel()
    return X_norm, libsize


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.8):
    """
    Compute the weighted‑cumulative diffusion:

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   @ data

    with geometric weights w_i = weight_decay**i.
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


def _lowrank_approximation(X, n_components, random_state=None):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using randomized SVD.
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


def _shrink_small_values_conditional(X, beta, thresh=0.7):
    """
    Shrink very small positive entries while leaving larger ones untouched.
    Mapping for 0 < x < `thresh` :   x → x²/(x+β) .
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


def _gene_sum_rescale(predicted, original, min_scale=0.5, max_scale=2.0):
    """Column‑wise scaling of `predicted` to match the column sums of `original`."""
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


def _build_transition_matrix_adaptive(X_rep, knn, n_jobs=2, eps=1e-12):
    """
    Construct a symmetrised, row‑stochastic transition matrix from a dense
    embedding using a *self‑tuning* Gaussian kernel.

    Parameters
    ----------
    X_rep : ndarray, shape (n_cells, n_dim)
        Cell embedding on which the neighbour search is performed.
    knn : int
        Number of neighbours (excluding the point itself).
    n_jobs : int, optional
        Number of parallel jobs for the neighbour search.

    Returns
    -------
    diff_op : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    """
    n_cells = X_rep.shape[0]
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,  # include the point itself
        metric="euclidean",
        n_jobs=n_jobs,
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # discard self‑edges
    distances = distances[:, 1:]    # shape (n_cells, knn)
    indices = indices[:, 1:]

    # per‑cell bandwidth σ_i = median distance to its k neighbours
    sigma = np.median(distances, axis=1)   # shape (n_cells,)
    sigma[sigma < eps] = 1.0

    # compute edge weights w_ij = exp( - d_ij² / (σ_i·σ_j) )
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    dists = distances.ravel()
    sigma_i = sigma[rows]
    sigma_j = sigma[cols]
    weight = np.exp(- (dists ** 2) / (sigma_i * sigma_j + eps))

    # build sparse affinity matrix
    A = sp.csr_matrix((weight, (rows, cols)), shape=(n_cells, n_cells))

    # symmetrise (A + Aᵀ) / 2
    A = (A + A.T) * 0.5

    # row‑normalise → transition matrix P
    row_sums = np.array(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = sp.diags(1.0 / row_sums)
    diff_op = inv_row.dot(A)
    return diff_op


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
    blend_alpha=0.75,
    beta_shrink=0.01,
    shrink_thresh=0.7,
    rescale_genes=True,
    gene_scale_min=0.7,
    gene_scale_max=1.3,
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style pipeline.

    The implementation follows the “reverse‑normalisation” order required for
    the Poisson‑norm constraint, but introduces three practical improvements:

    1. **Adaptive, self‑tuning kernel** for the K‑NN graph.
    2. **Correct inverse √‑transform** (multiply by the original √‑library size
       before squaring and subtract the offset).
    3. **Heavier weighting of higher‑order diffusion** (default `weight_decay=0.8`).

    The routine still contains optional low‑rank reconstruction, blending,
    gene‑wise rescaling and conditional shrinkage – all tunable via the
    arguments.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, n_hvg, offset, weight_decay, cumulative,
    lowrank_components, blend_alpha, beta_shrink, shrink_thresh,
    rescale_genes, gene_scale_min, gene_scale_max, random_state,
    n_jobs, verbose : see docstring of the reference implementation.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float32 – fast arithmetic, acceptable memory for PBMC
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # Sensible defaults (these have been tuned on PBMC)
    if knn is None:
        knn = max(15, int(0.015 * n_cells))
    if t is None:
        t = 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(1, n_pca // 2)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑parameters:")
        for k, v in {
            "knn": knn,
            "t": t,
            "n_pca": n_pca,
            "n_hvg": n_hvg,
            "offset": offset,
            "weight_decay": weight_decay,
            "cumulative": cumulative,
            "lowrank_components": lowrank_components,
            "blend_alpha": blend_alpha,
            "beta_shrink": beta_shrink,
            "shrink_thresh": shrink_thresh,
            "rescale_genes": rescale_genes,
            "gene_scale_min": gene_scale_min,
            "gene_scale_max": gene_scale_max,
        }.items():
            print(f"   {k}: {v}")

    # ------------------------------------------------------------------
    # 1️⃣ √‑variance stabilising transform + row normalisation
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)   # rows sum to 1

    # ------------------------------------------------------------------
    # 2️⃣ Build graph on log‑CPM representation (standard MAGIC choice)
    # ------------------------------------------------------------------
    # a) library‑size normalisation to 10 000 counts per cell
    eps = 1e-12
    libsize_raw = X_arr.sum(axis=1, keepdims=True)
    libsize_raw[libsize_raw < eps] = 1.0
    X_cpm = X_arr / libsize_raw * 1e4

    # b) log1p transform
    X_log = np.log1p(X_cpm).astype(np.float32, copy=False)

    # c) HVG selection on log‑space
    hvgs = _select_hvg(X_log, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    # d) PCA (centered) on selected genes
    if n_pca is None or n_pca <= 0 or n_pca >= hvgs.size:
        X_rep = X_log[:, hvgs]                     # no reduction
    else:
        X_centered = X_log[:, hvgs] - X_log[:, hvgs].mean(axis=0)
        svd = TruncatedSVD(
            n_components=n_pca,
            algorithm="randomized",
            n_iter=5,
            random_state=rnd,
        )
        X_rep = svd.fit_transform(X_centered)

    # e) Transition matrix with adaptive kernel
    diff_op = _build_transition_matrix_adaptive(
        X_rep, knn=knn, n_jobs=n_jobs
    )

    # ------------------------------------------------------------------
    # 3️⃣ Diffuse the *full* √‑normalised matrix
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _weighted_cumulative_diffuse(
                X_norm, diff_op, t, weight_decay=weight_decay
            )
        else:
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_norm.copy()

    # ------------------------------------------------------------------
    # 4️⃣ Optional low‑rank reconstruction
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank projection (k = {})".format(
                lowrank_components))
        diffused = _lowrank_approximation(
            diffused, lowrank_components, random_state=rnd
        )

    # ------------------------------------------------------------------
    # 5️⃣ Blend with the raw normalised matrix (avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α = {})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 6️⃣ **Correct inverse √‑transform**
    #    (multiply by original √‑library size first, then square and subtract offset)
    # ------------------------------------------------------------------
    # back to √‑scale
    back_sqrt = diffused * libsize_sqrt[:, None]          # shape (cells, genes)
    # square and remove the offset
    denoised = back_sqrt ** 2 - offset
    # enforce non‑negativity
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 7️⃣ Optional gene‑wise re‑balancing (clip to avoid extremes)
    # ------------------------------------------------------------------
    if rescale_genes:
        if verbose:
            print("[magic_denoise] gene‑wise rescaling (clip [{}, {}])".format(
                gene_scale_min, gene_scale_max))
        denoised = _gene_sum_rescale(
            denoised, X_arr,
            min_scale=gene_scale_min,
            max_scale=gene_scale_max,
        )

    # ------------------------------------------------------------------
    # 8️⃣ Conditional shrinkage of very small positives (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β = {}, thresh = {})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 9️⃣ Final safety – non‑negative, finite values
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    np.nan_to_num(denoised, copy=False, nan=0.0, posinf=denoised.max())

    # ------------------------------------------------------------------
    # 🎉 Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return denoised
