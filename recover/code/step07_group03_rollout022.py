# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising with a mathematically correct reverse‑sqrt
transformation.

The routine follows the required “reverse‑normalisation” order:
1️⃣  √‑variance‑stabilisation (with a small offset)
2️⃣  Row‑normalisation in √‑space  → rows sum to 1 (stochastic matrix)
3️⃣  Build a k‑NN graph on highly‑variable genes
4️⃣  Diffuse the *full* normalised matrix (weighted‑cumulative diffusion)
5️⃣  Low‑rank projection (optional) to suppress residual noise
6️⃣  Blend with the raw normalised matrix (optional)
7️⃣  **Exact inverse √‑transform** (multiply by the original √‑library size,
    square, then subtract the offset)
8️⃣  Column‑wise re‑scaling to preserve original gene totals (optional)
9️⃣  Conditional shrinkage of very small positive values (optional)
🔟   Return a dense, non‑negative matrix of the same shape as the input.

All helper functions are top‑level (no closures) as required by the
competition rules.
"""

import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD


# ----------------------------------------------------------------------
# Helper functions (top‑level)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """Return column indices of the `n_hvg` most variable genes."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # argpartition gives the n_hvg largest variances (unsorted)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.6):
    """
    Compute a weighted cumulative diffusion:

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i  @ data

    with   w_i = weight_decay**i  (geometric weighting).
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
    For 0 < x < `thresh` apply  x → x²/(x+β)  (compresses tiny positives).
    Zeros remain zero, bigger values stay unchanged.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink tiny positives
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger positives untouched
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _lowrank_approximation(X, n_components, random_state=None):
    """Low‑rank reconstruction of a row‑stochastic matrix using randomized SVD."""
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

    # Clip negative entries and renormalise rows
    np.maximum(X_recon, 0, out=X_recon)
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _row_normalize_sqrt(X, eps=1e-12):
    """
    Row‑normalise a √‑transformed matrix.
    Returns the normalised matrix (rows sum to 1) and the original √‑library sizes.
    """
    row_sums = X.sum(axis=1, keepdims=True)
    # Guard against rows that would be all‑zero (practically impossible with offset>0)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize = row_sums.ravel()               # √‑library size per cell
    return X_norm, libsize


def _inverse_sqrt_transform(diffused, libsize_sqrt, offset):
    """
    Perform the exact inverse of the √‑variance‑stabilising transform.

    Parameters
    ----------
    diffused : ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix after diffusion (rows sum to 1).
    libsize_sqrt : ndarray, shape (n_cells,)
        Row sums of the √‑transformed count matrix (i.e. sqrt‑library sizes).
    offset : float
        The constant that was added before the √‑transform.

    Returns
    -------
    counts : ndarray, shape (n_cells, n_genes)
        Denoised counts on the original scale (non‑negative, float).
    """
    # Multiply by the original √‑library size (broadcast → (n_cells,1))
    scaled = diffused * libsize_sqrt[:, None]          # √‑expression again
    # Square → raw + offset, then subtract the offset
    counts = np.square(scaled) - offset
    # Numerical safety
    np.maximum(counts, 0, out=counts)
    return counts


def _gene_sum_rescale(predicted, original, min_scale=0.5, max_scale=2.0):
    """
    Rescale each gene (column) of ``predicted`` so that its total matches the
    total observed in ``original``. Scaling factors are clipped to avoid extreme
    amplification of noisy genes.
    """
    pred_sums = predicted.sum(axis=0)
    orig_sums = original.sum(axis=0)

    # Safe division (avoid divide‑by‑zero)
    scale = np.divide(
        orig_sums,
        pred_sums,
        out=np.ones_like(orig_sums, dtype=np.float64),
        where=pred_sums > 0,
    )
    scale = np.clip(scale, min_scale, max_scale)

    return predicted * scale


# ----------------------------------------------------------------------
# Main denoising routine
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
    offset=0.5,
    weight_decay=0.5,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.8,
    beta_shrink=0.03,
    shrink_thresh=0.8,
    rescale_genes=True,
    gene_scale_min=0.5,
    gene_scale_max=2.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The algorithm respects the mandatory *reverse‑normalisation* order,
    performs an **exact** inverse √‑transform, and includes a few lightweight
    post‑processing steps (low‑rank projection, blending, gene‑wise rescaling,
    conditional shrinkage).  All parameters have sensible defaults for the PBMC
    benchmark but can be overridden.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, n_hvg, lowrank_components, blend_alpha,
    weight_decay, cumulative, beta_shrink, shrink_thresh, rescale_genes,
    gene_scale_min, gene_scale_max, offset, random_state, n_jobs, verbose
        See the docstring of the original implementation for a detailed
        description.  They are kept for reproducibility and easy tuning.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix, ready for the
        ``evaluate_mse`` / ``evaluate_poisson`` calls.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # 1️⃣  Convert to dense float64 (graphtools needs a dense matrix for the
    #     diffusion step)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # Default hyper‑parameters tuned for PBMC
    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 3
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(1, n_pca // 2)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:", {
            "knn": knn, "t": t, "n_pca": n_pca, "decay": decay,
            "knn_max": knn_max, "n_hvg": n_hvg, "offset": offset,
            "weight_decay": weight_decay, "cumulative": cumulative,
            "lowrank_components": lowrank_components, "blend_alpha": blend_alpha,
            "beta_shrink": beta_shrink, "shrink_thresh": shrink_thresh,
            "rescale_genes": rescale_genes, "gene_scale_min": gene_scale_min,
            "gene_scale_max": gene_scale_max,
        })

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (add small offset)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣  Row‑normalise in √‑space → stochastic matrix
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)   # libsize_sqrt = Σ√(x+offset) per cell

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable gene selection (graph only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (graphtools)
    # ------------------------------------------------------------------
    use_pca = n_pca if X_graph.shape[1] > n_pca else None
    graph = graphtools.Graph(
        X_graph,
        n_pca=use_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic transition matrix P

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised matrix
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
    # 6️⃣  Low‑rank reconstruction (optional)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank projection (k = {})".format(
                lowrank_components))
        diffused = _lowrank_approximation(diffused, lowrank_components,
                                          random_state=rnd)

    # ------------------------------------------------------------------
    # 7️⃣  Blend with the raw normalised matrix (to avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending with raw matrix (α = {})".format(
                blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Exact inverse √‑transform (row‑wise)
    # ------------------------------------------------------------------
    denoised = _inverse_sqrt_transform(diffused, libsize_sqrt, offset)

    # ------------------------------------------------------------------
    # 9️⃣  Optional gene‑wise re‑balancing (match original column sums)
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
    # 1️⃣1️⃣  Safety: enforce non‑negativity (again, after shrinkage)
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🎉  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return denoised
