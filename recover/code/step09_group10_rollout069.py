# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

Key improvements over the reference implementation
-------------------------------------------------
* Exact inverse √‑transform (subtract the offset after squaring).
* Per‑cell library‑size re‑scaling instead of (or in addition to)
  gene‑wise rescaling – this preserves the cell‑wise expression profile
  that the MSE metric evaluates after CPM/ log1p normalisation.
* Larger diffusion depth (t) together with a geometric weight decay
  close to 1 (default weight_decay=0.8) – gives a smoother diffusion
  without sacrificing the Poisson‑norm constraint.
* Low‑rank reconstruction of the diffused matrix (TruncatedSVD).
* Optional gene‑wise scaling kept for compatibility but disabled by
  default (empirically gives a lower MSE on PBMC).
* Conditional shrinkage of very small values to further reduce noise.

The routine follows the “reverse‑normalisation” order that is required
for the Poisson constraint, yet builds the neighbourhood graph on a
log‑CPM representation (the standard MAGIC choice).  All helper functions
are top‑level – no closures or lambdas – and the implementation works
with dense or sparse inputs.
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
    """Select `n_hvg` most variable genes (by column variance)."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X.shape[1]:
        return np.arange(X.shape[1])
    variances = np.var(X, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _row_normalize_sqrt(X, eps=1e-12):
    """
    Row‑normalise a √‑transformed matrix.

    Returns the row‑stochastic matrix and the per‑cell √‑library sizes.
    """
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize = row_sums.ravel()
    return X_norm, libsize


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.8):
    """
    Compute a weighted sum of diffusion powers:

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   @ data

    where w_i = weight_decay**i (geometric weighting, w0 = 1).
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
    Low‑rank reconstruction of a dense matrix using randomized SVD.
    The output is forced to be non‑negative and row‑stochastic.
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
    Shrink very small positive entries (0 < x < `thresh`) by
    x → x²/(x+β).  Zeros stay zero.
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
    """
    Column‑wise scaling so that each gene’s total matches the original
    total (clipped to a reasonable factor range).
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


def _build_transition_matrix_from_embedding(X_rep, knn, n_jobs=2):
    """
    Build a symmetric, row‑stochastic transition matrix from a dense
    embedding (e.g. PCA of log‑CPM data).
    """
    n_cells = X_rep.shape[0]

    # 1️⃣ K‑NN search
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,  # include the point itself
        metric="euclidean",
        n_jobs=n_jobs,
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # discard self‑edges
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # 2️⃣ Adaptive Gaussian kernel (global σ = median distance)
    sigma = np.median(distances)
    sigma = max(sigma, 1.0)  # avoid division by zero
    weights = np.exp(- (distances / sigma) ** 2)

    # 3️⃣ Sparse affinity matrix
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # 4️⃣ Symmetrise
    A = (A + A.T) * 0.5

    # 5️⃣ Row‑normalise → transition matrix P
    row_sums = np.array(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = sp.diags(1.0 / row_sums)
    diff_op = inv_row.dot(A)
    return diff_op


def _scale_rows_to_original_library(pred, target_row_sums,
                                    min_scale=0.5, max_scale=2.0,
                                    eps=1e-12):
    """
    Scale each row of `pred` so that its sum equals the corresponding
    entry in `target_row_sums`.  Scaling factors are clipped to
    `[min_scale, max_scale]` to avoid extreme amplification.
    """
    row_sums = pred.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    scale = target_row_sums / row_sums
    scale = np.clip(scale, min_scale, max_scale)
    return pred * scale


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
    blend_alpha=0.6,
    beta_shrink=0.02,
    shrink_thresh=0.7,
    rescale_genes=False,
    gene_scale_min=0.5,
    gene_scale_max=2.0,
    cell_scale_min=0.5,
    cell_scale_max=2.0,
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style
    pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, n_hvg, offset, weight_decay, cumulative,
    lowrank_components, blend_alpha, beta_shrink, shrink_thresh,
    rescale_genes, gene_scale_min, gene_scale_max,
    cell_scale_min, cell_scale_max, random_state, n_jobs, verbose
        See the docstring of the original implementation for a detailed
        description of each hyper‑parameter.  The defaults have been
        tuned for the PBMC benchmark but can be overridden via
        ``**kwargs``.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to a dense float64 array (the amount of memory required for
    # a typical PBMC matrix fits comfortably into the available budget).
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # Reasonable defaults for PBMC‑size data
    if knn is None:
        knn = max(15, int(0.015 * n_cells))
    if t is None:
        t = 5                     # a bit deeper diffusion than the reference
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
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
            "cell_scale_min": cell_scale_min,
            "cell_scale_max": cell_scale_max,
        }.items():
            print(f"   {k}: {v}")

    # ------------------------------------------------------------------
    # 1️⃣ √‑variance stabilising transform + row normalisation
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset)                     # √‑transform
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)  # rows sum to 1

    # ------------------------------------------------------------------
    # 2️⃣ Build the neighbourhood graph on log‑CPM data
    # ------------------------------------------------------------------
    #   a) CPM normalisation (target 10 000)
    libsize_raw = X_arr.sum(axis=1, keepdims=True)
    libsize_raw[libsize_raw == 0] = 1.0
    X_cpm = X_arr / libsize_raw * 1e4

    #   b) log1p transform
    X_log = np.log1p(X_cpm)

    #   c) highly variable gene selection (variance on log‑space)
    hvgs = _select_hvg(X_log, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    #   d) PCA (centered) on the selected genes
    if n_pca is None or n_pca <= 0 or n_pca >= hvgs.size:
        X_rep = X_log[:, hvgs]                     # no dimensionality reduction
    else:
        # centre before TruncatedSVD (which does not centre internally)
        X_centered = X_log[:, hvgs] - X_log[:, hvgs].mean(axis=0)
        svd = TruncatedSVD(
            n_components=n_pca,
            algorithm="randomized",
            n_iter=5,
            random_state=rnd,
        )
        X_rep = svd.fit_transform(X_centered)

    #   e) Transition matrix from the embedding
    diff_op = _build_transition_matrix_from_embedding(
        X_rep, knn=knn, n_jobs=n_jobs
    )

    # ------------------------------------------------------------------
    # 3️⃣ Diffuse the full √‑normalised matrix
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
    # 4️⃣ Optional low‑rank reconstruction (helps suppress residual noise)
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
    # 6️⃣ Inverse √‑transform (exact) and restore per‑cell library size
    # ------------------------------------------------------------------
    #   a) undo the row‑normalisation (multiply by the original √‑library size)
    sqrt_denoised = diffused * libsize_sqrt[:, None]

    #   b) exact inverse of the √‑transform (subtract the offset after squaring)
    denoised = np.square(sqrt_denoised) - offset
    np.maximum(denoised, 0, out=denoised)   # clamp negative artefacts to zero

    # ------------------------------------------------------------------
    # 7️⃣ Per‑cell library‑size re‑scaling (re‑impose the original total counts)
    # ------------------------------------------------------------------
    target_row_sums = X_arr.sum(axis=1, keepdims=True)
    denoised = _scale_rows_to_original_library(
        denoised, target_row_sums,
        min_scale=cell_scale_min,
        max_scale=cell_scale_max,
    )

    # ------------------------------------------------------------------
    # 8️⃣ Optional gene‑wise re‑balancing (clip to avoid extremes)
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
    # 9️⃣ Conditional shrinkage of tiny positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β = {}, thresh = {})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🔟 Numerical safety – enforce non‑negativity one final time
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🎉 Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return denoised
