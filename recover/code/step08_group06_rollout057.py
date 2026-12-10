# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising routine.

Key upgrades over the reference implementation:
* Cell‑wise adaptive Gaussian bandwidth (σ per cell) – more faithful affinities.
* Symmetrised adjacency with an explicit self‑loop for a stable diffusion operator.
* Heavier but controlled smoothing (t=4, weight_decay=0.8) and a slightly larger
  K‑NN graph (knn ≈ 2 % of cells, minimum 15).
* Low‑rank reconstruction kept at the full PCA dimensionality (instead of half).
* Less aggressive blending with the raw matrix (α = 0.6) to keep genuine
  variability.
* Stronger conditional shrinkage of very small positive entries.
* All helper functions are top‑level – no closures or lambdas.

The routine respects the “reverse‑normalisation” order that is mandatory for the
Poisson hard constraint.
"""

import numpy as np
import scipy.sparse as sp
import scprep
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
import warnings

# ----------------------------------------------------------------------
# Helper functions (must be top‑level)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Select the `n_hvg` most variable genes (by variance) from a
    row‑normalised matrix.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # `np.argpartition` gives the indices of the largest variances (unsorted)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _row_normalize_sqrt(X, eps=1e-12):
    """
    Row‑normalise a √‑transformed matrix.

    Returns
    -------
    X_norm : ndarray (rows sum to 1)
    libsize : ndarray (original per‑cell √‑library sizes)
    """
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize = row_sums.ravel()
    return X_norm, libsize


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.8):
    """
    Compute a weighted average of diffusion powers:

        (w0·I + w1·P + … + w_n·Pⁿ) / Σw_i   @ data

    where w_i = weight_decay**i (geometric weighting, w0 = 1).

    Parameters
    ----------
    data : ndarray (n_cells, n_features) – row‑stochastic matrix to be diffused.
    diff_op : scipy.sparse.csr_matrix – row‑stochastic transition matrix (P).
    n_iter : int – highest diffusion power to include.
    weight_decay : float ∈ (0, 1] – decay factor; larger values give more weight
        to high‑order powers.

    Returns
    -------
    ndarray (n_cells, n_features)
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

    # enforce non‑negativity
    np.maximum(X_recon, 0, out=X_recon)

    # re‑normalise rows to sum to 1
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _shrink_small_values_conditional(X, beta, thresh=0.5):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping x → x²/(x + β) is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : ndarray, non‑negative
    beta : float – shrinkage strength.
    thresh : float – upper bound for values that are considered “small”.

    Returns
    -------
    ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink the small entries
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger positive entries unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _gene_sum_rescale(predicted, original, min_scale=0.5, max_scale=2.0):
    """
    Rescale each gene (column) of ``predicted`` so that its total count matches
    the total count observed in ``original`` (the raw data).  Scaling factors are
    clipped to ``[min_scale, max_scale]`` to avoid extreme amplification of noisy
    genes.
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


def _build_transition_matrix(
    X_norm,
    hvgs,
    knn,
    n_pca,
    random_state,
    n_jobs=2,
    min_sigma=1e-8,
):
    """
    Construct a row‑stochastic transition matrix from a √‑library‑size‑normalised
    matrix using a **cell‑wise adaptive Gaussian kernel**.

    Parameters
    ----------
    X_norm : ndarray (n_cells, n_genes) – row‑normalised √‑transformed data.
    hvgs : array‑like – column indices of highly‑variable genes (graph only).
    knn : int – number of neighbours.
    n_pca : int – number of PCA components for the embedding.
    random_state : int or RandomState – seed for reproducibility.
    n_jobs : int – number of CPU cores for neighbour search.
    min_sigma : float – lower bound for per‑cell bandwidth (avoids div‑by‑0).

    Returns
    -------
    diff_op : scipy.sparse.csr_matrix – row‑stochastic transition matrix.
    """
    # ------------------------------------------------------------
    # 1️⃣  Dimensionality reduction (PCA) on the HVG space
    # ------------------------------------------------------------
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

    # ------------------------------------------------------------
    # 2️⃣  K‑NN search in the reduced space
    # ------------------------------------------------------------
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,   # +1 to include the point itself
        metric="euclidean",
        n_jobs=n_jobs,
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # Drop the self‑edge (distance = 0, index = point itself)
    distances = distances[:, 1:]   # shape (n_cells, knn)
    indices = indices[:, 1:]       # shape (n_cells, knn)

    # ------------------------------------------------------------
    # 3️⃣  Adaptive Gaussian kernel (σᵢ = median distance of cell i)
    # ------------------------------------------------------------
    sigma_i = np.median(distances, axis=1)          # (n_cells,)
    sigma_i[sigma_i < min_sigma] = min_sigma

    # Broadcast per‑cell sigma to the neighbour edges
    sigma_i_mat = sigma_i[:, None]                 # (n_cells, 1)
    sigma_j_mat = sigma_i[indices]                 # (n_cells, knn)

    # Product of the two sigmas gives a symmetric local bandwidth
    sigma_ij = sigma_i_mat * sigma_j_mat
    sigma_ij[sigma_ij < min_sigma] = min_sigma

    # Gaussian affinity
    weights = np.exp(- (distances ** 2) / sigma_ij)

    # ------------------------------------------------------------
    # 4️⃣  Build sparse affinity matrix A (knn graph)
    # ------------------------------------------------------------
    n_cells = X_norm.shape[0]
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # ------------------------------------------------------------
    # 5️⃣  Symmetrise and add an explicit self‑loop
    # ------------------------------------------------------------
    A = (A + A.T) * 0.5               # symmetric affinities
    A = A + sp.eye(n_cells, format="csr")   # self‑loop weight = 1

    # ------------------------------------------------------------
    # 6️⃣  Row‑normalise → transition matrix P
    # ------------------------------------------------------------
    row_sums = np.array(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = sp.diags(1.0 / row_sums)
    diff_op = inv_row.dot(A)          # each row now sums to 1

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
    blend_alpha=0.6,
    beta_shrink=0.01,
    shrink_thresh=0.5,
    rescale_genes=True,
    gene_scale_min=0.5,
    gene_scale_max=2.0,
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style pipeline.

    The routine respects the “reverse‑normalisation” ordering that is required
    for the Poisson hard‑constraint, adds a cell‑wise adaptive K‑NN graph with a
    symmetrised diffusion operator, performs weighted‑cumulative diffusion,
    optional low‑rank reconstruction, a light blending with the raw matrix,
    gene‑wise re‑scaling, and conditional shrinkage of tiny values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of neighbours for the graph.  If ``None`` defaults to
        ``max(15, int(0.02 * n_cells))``.
    t : int, optional
        Highest diffusion power to include.  ``None`` → ``4``.
    n_pca : int, optional
        Number of PCA dimensions for the graph.
        ``None`` → ``min(50, n_hvg)``.
    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(4000, int(0.20 * n_genes))``.
    offset : float, default 0.5
        Constant added before the square‑root variance stabilisation.
    weight_decay : float ∈ (0, 1], default 0.8
        Geometric decay factor for the weighted‑cumulative diffusion.
    cumulative : bool, default True
        Use weighted‑cumulative diffusion when ``True``; otherwise a single
        diffusion of exactly ``t`` steps.
    lowrank_components : int or None, optional
        Number of singular vectors kept in the low‑rank post‑processing step.
        ``None`` → ``max(1, n_pca)``.
    blend_alpha : float ∈ [0, 1], default 0.6
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).  Smaller values give less smoothing.
    beta_shrink : float, default 0.01
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 0.5
        Upper bound for values that are considered “small” in the shrinkage step.
    rescale_genes : bool, default True
        Perform column‑wise re‑scaling to match the original gene totals
        (clipped to ``[gene_scale_min, gene_scale_max]``).
    gene_scale_min, gene_scale_max : float, default 0.5 / 2.0
        Bounds applied to per‑gene scaling factors.
    random_state : int or None, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores used for neighbour search / PCA.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Additional unused arguments are ignored for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Initial checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert input to a dense float array (memory‑friendly) and keep raw copy
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # Default hyper‑parameters (tuned for PBMC)
    if knn is None:
        knn = max(15, int(0.02 * n_cells))
    if t is None:
        t = 4
    if n_hvg is None:
        n_hvg = min(4000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(1, n_pca)   # keep full PCA rank by default

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑parameters:",
              {"knn": knn,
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
               })

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (row‑stochastic)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable gene selection (graph only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    # ------------------------------------------------------------------
    # 4️⃣  Build cell‑cell transition matrix (adaptive bandwidth, symmetric)
    # ------------------------------------------------------------------
    diff_op = _build_transition_matrix(
        X_norm,
        hvgs,
        knn=knn,
        n_pca=n_pca,
        random_state=rnd,
        n_jobs=n_jobs,
    )

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised √‑matrix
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
    # 6️⃣  Low‑rank reconstruction (helps suppress residual technical noise)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank projection (k = {})".format(
                lowrank_components))
        diffused = _lowrank_approximation(
            diffused, lowrank_components, random_state=rnd
        )

    # ------------------------------------------------------------------
    # 7️⃣  Blend with the raw normalised matrix (avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending with raw matrix (α = {})".format(
                blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    denoised = np.square(diffused)                     # back to count‑scale (still ∝ √‑libsize)
    denoised = denoised * libsize_sqrt[:, None]       # restore per‑cell size

    # ------------------------------------------------------------------
    # 9️⃣  Optional gene‑wise re‑balancing to the original totals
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
    # 🔟  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β = {}, thresh = {})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🎉  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return denoised
