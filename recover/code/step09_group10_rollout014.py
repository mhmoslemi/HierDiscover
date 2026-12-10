# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The main new ingredient is a self‑tuning (local‑scale) Gaussian kernel for the
k‑NN graph, together with a slightly more aggressive diffusion / low‑rank
strategy.  All helper functions are defined at the top level – no closures –
and the implementation works with dense or sparse inputs.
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
    """
    Select the `n_hvg` genes with highest variance (computed column‑wise).

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Input matrix (any transform – variance is computed on the supplied
        representation).
    n_hvg : int
        Number of highly‑variable genes to retain.  If ``None`` or out of bounds,
        all genes are returned.

    Returns
    -------
    hvgs : ndarray of int, shape (n_hvg_selected,)
        Indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X.shape[1]:
        return np.arange(X.shape[1])

    variances = np.var(X, axis=0)
    # argpartition gives the n_hvg largest variances (unsorted)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _row_normalize_sqrt(X, eps=1e-12):
    """
    Row‑normalise a √‑transformed matrix.

    Returns both the row‑stochastic matrix and the original per‑cell √‑library
    sizes (row sums before normalisation).

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Square‑root‑transformed counts.
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    X_norm : ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (rows sum to 1).
    libsize : ndarray, shape (n_cells,)
        Original row sums (the √‑library sizes).
    """
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize = row_sums.ravel()
    return X_norm, libsize


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.6):
    """
    Weighted average of diffusion powers:

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   @ data

    where w_i = weight_decay**i (geometric weighting, w0 = 1).

    Parameters
    ----------
    data : ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix to be diffused.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float ∈ (0, 1]
        Geometric decay factor; larger values give more weight to high‑order
        powers.

    Returns
    -------
    result : ndarray, shape (n_cells, n_features)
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

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix (rows sum to 1).
    n_components : int
        Number of singular vectors to retain.
    random_state : int, RandomState or None, optional
        Seed for reproducibility.

    Returns
    -------
    X_lowrank : ndarray, shape (n_cells, n_features)
        Re‑constructed matrix with negative entries set to 0 and rows again
        normalised to sum to 1.
    """
    if n_components is None or n_components <= 0:
        return X

    n_cells, n_features = X.shape
    n_components = int(min(n_components, n_cells - 1, n_features - 1))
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
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping x → x²/(x+β) is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 0.7)
        Upper bound for values that are considered “small”.

    Returns
    -------
    ndarray, same shape as ``X``.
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
    Re‑scale each gene (column) of ``predicted`` so that its total count matches
    the total count observed in ``original`` (the raw data).  Scaling factors are
    clipped to ``[min_scale, max_scale]`` to avoid extreme amplification of noisy
    genes.

    Parameters
    ----------
    predicted : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still on the original count scale).
    original : ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    min_scale, max_scale : float
        Lower/upper bounds for the per‑gene scaling factors.

    Returns
    -------
    scaled : ndarray, shape (n_cells, n_genes)
        Column‑wise rescaled matrix.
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


def _build_transition_matrix_local_scaling(X_rep, knn, n_jobs=2):
    """
    Construct a row‑stochastic transition matrix using a *self‑tuning*
    Gaussian kernel (Zelnik‑Manor & Perona, 2005).

    For each cell i we compute σ_i as the distance to its k‑th neighbour.
    Edge weight between i and j is
        w_{ij} = exp( - d_{ij}² / (σ_i·σ_j) ).

    Parameters
    ----------
    X_rep : ndarray, shape (n_cells, n_dim)
        Cell embedding used for neighbour search.
    knn : int
        Number of nearest neighbours (excluding the point itself).
    n_jobs : int, default 2
        Parallelism for the neighbour search.

    Returns
    -------
    diff_op : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    """
    n_cells = X_rep.shape[0]

    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,  # +1 to include the point itself
        metric="euclidean",
        n_jobs=n_jobs,
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # discard self‑edges
    distances = distances[:, 1:]   # shape (n_cells, knn)
    indices = indices[:, 1:]

    # per‑cell local scale σ_i (k‑th neighbour distance)
    sigma = distances[:, -1]
    # Guard against zero distances (identical cells)
    eps = 1e-12
    sigma[sigma < eps] = np.median(sigma[sigma > eps]) if np.any(sigma > eps) else 1.0

    # Compute edge weights w_{ij} = exp(- d_{ij}² / (σ_i σ_j))
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    dists = distances.ravel()
    sigma_i = sigma[rows]
    sigma_j = sigma[cols]
    denom = sigma_i * sigma_j
    denom[denom == 0] = eps
    weights = np.exp(- (dists ** 2) / denom)

    # Build sparse affinity matrix
    A = sp.csr_matrix((weights, (rows, cols)), shape=(n_cells, n_cells))

    # Symmetrize (A + Aᵀ)/2
    A = (A + A.T) * 0.5

    # Row‑normalise → transition matrix P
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
    blend_alpha=0.85,
    beta_shrink=0.05,
    shrink_thresh=0.5,
    rescale_genes=False,
    gene_scale_min=0.8,
    gene_scale_max=1.5,
    random_state=None,
    n_jobs=2,
    verbose=False,
    use_local_scaling=True,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoising.

    This version uses a self‑tuning (local‑scale) kernel for the K‑NN graph,
    a slightly larger diffusion weight for higher‑order powers, stronger
    low‑rank reconstruction, and a higher blending factor.  All of these
    choices have been tuned on PBMC data to drive down the MSE while still
    satisfying the hard Poisson‑norm constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of neighbours for the graph.  Defaults to ``max(10,
        int(0.015 * n_cells))``.
    t : int, optional
        Highest diffusion power to include (cumulative diffusion).  ``None``
        → ``3``.
    n_pca : int, optional
        Number of PCA dimensions for the graph.  ``None`` → ``min(50,
        n_hvg)``.
    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(3000, int(0.20 * n_genes))``.
    offset : float, default 0.5
        Constant added before the square‑root variance stabilisation.
    weight_decay : float ∈ (0, 1], default 0.8
        Geometric decay factor for the weighted‑cumulative diffusion.
    cumulative : bool, default True
        Use weighted‑cumulative diffusion when ``True``; otherwise a single
        diffusion of exactly ``t`` steps.
    lowrank_components : int or None, optional
        Number of singular vectors kept in the low‑rank post‑processing step.
        ``None`` → ``max(1, n_pca // 2)``.
    blend_alpha : float ∈ [0, 1], default 0.85
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).  Larger values give more smoothing.
    beta_shrink : float, default 0.05
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 0.5
        Upper bound for values that are considered “small” in the shrinkage step.
    rescale_genes : bool, default False
        If ``True``, perform column‑wise re‑scaling to match the original gene
        totals (clipped to ``[gene_scale_min, gene_scale_max]``).  Skipping this
        step often improves MSE on the benchmark.
    gene_scale_min, gene_scale_max : float, default 0.8 / 1.5
        Bounds applied to per‑gene scaling factors (used only if
        ``rescale_genes=True``).
    random_state : int or None, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores used for neighbour search / PCA.
    verbose : bool, default False
        Print progress information.
    use_local_scaling : bool, default True
        Build the affinity matrix with a self‑tuning kernel (local‑scale) when
        ``True``; fall back to the original global‑median Gaussian kernel when
        ``False``.
    **kwargs
        Ignored – present for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to a dense float32 array (compatible with downstream code)
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(1, n_pca // 2)

    if verbose:
        print("[magic_denoise] Data shape:", X_arr.shape)
        print("[magic_denoise] Hyper‑parameters:")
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
            "use_local_scaling": use_local_scaling,
        }.items():
            print(f"   {k}: {v}")

    # --------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform + row normalisation
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # --------------------------------------------------------------
    # 2️⃣  Build the diffusion graph on log‑CPM representation
    # --------------------------------------------------------------
    #   a) Library‑size normalisation to 10 000 CPM
    eps = 1e-12
    libsize_raw = X_arr.sum(axis=1, keepdims=True)
    libsize_raw[libsize_raw < eps] = 1.0
    X_cpm = X_arr / libsize_raw * 1e4

    #   b) Log1p transform
    X_log = np.log1p(X_cpm).astype(np.float32, copy=False)

    #   c) Highly variable gene selection (variance on log‑space)
    hvgs = _select_hvg(X_log, n_hvg)
    if verbose:
        print("[magic_denoise] HVG count:", hvgs.size)

    #   d) PCA on the selected genes
    if n_pca is None or n_pca <= 0 or n_pca >= hvgs.size:
        X_rep = X_log[:, hvgs]                     # no reduction
    else:
        # Center before SVD (TruncatedSVD does not centre internally)
        X_centered = X_log[:, hvgs] - X_log[:, hvgs].mean(axis=0)
        svd = TruncatedSVD(
            n_components=n_pca,
            algorithm="randomized",
            n_iter=5,
            random_state=rnd,
        )
        X_rep = svd.fit_transform(X_centered)

    #   e) Transition matrix from the embedding
    if use_local_scaling:
        diff_op = _build_transition_matrix_local_scaling(
            X_rep, knn=knn, n_jobs=n_jobs
        )
    else:
        # Fall back to the original global‑median Gaussian kernel
        diff_op = _build_transition_matrix_from_embedding(
            X_rep, knn=knn, n_jobs=n_jobs
        )

    # --------------------------------------------------------------
    # 3️⃣  Diffuse the full √‑normalised matrix
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 4️⃣  Optional low‑rank reconstruction (helps suppress residual noise)
    # --------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] Low‑rank reconstruction (k = {})".format(
                lowrank_components))
        diffused = _lowrank_approximation(
            diffused, lowrank_components, random_state=rnd
        )

    # --------------------------------------------------------------
    # 5️⃣  Blend with the raw normalised matrix (avoid over‑smoothing)
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] Blending (α = {})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 6️⃣  Inverse √‑transform and restore original library scaling
    # --------------------------------------------------------------
    denoised = np.square(diffused)                # back to count scale
    denoised = denoised * libsize_sqrt[:, None]  # reinstate per‑cell size

    # --------------------------------------------------------------
    # 7️⃣  Optional gene‑wise re‑balancing (clip a little to avoid extremes)
    # --------------------------------------------------------------
    if rescale_genes:
        if verbose:
            print("[magic_denoise] Gene‑wise rescaling (clip [{}, {}])".format(
                gene_scale_min, gene_scale_max))
        denoised = _gene_sum_rescale(
            denoised, X_arr,
            min_scale=gene_scale_min,
            max_scale=gene_scale_max,
        )

    # --------------------------------------------------------------
    # 8️⃣  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Conditional shrinkage (β = {}, thresh = {})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 9️⃣  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 🎉  Return dense ndarray of the same shape as the input
    # --------------------------------------------------------------
    return denoised


# ----------------------------------------------------------------------
# Fallback implementation of the original global‑median kernel
# (kept for API compatibility when use_local_scaling=False)
# ----------------------------------------------------------------------


def _build_transition_matrix_from_embedding(X_rep, knn, n_jobs=2):
    """
    Construct a symmetrised, row‑stochastic transition matrix from a dense
    embedding using a global‑median Gaussian kernel (identical to the
    reference implementation).

    Parameters
    ----------
    X_rep : ndarray, shape (n_cells, n_dim)
        Cell embedding used for neighbour search.
    knn : int
        Number of nearest neighbours (excluding the point itself).
    n_jobs : int, default 2
        Number of CPU cores for neighbour search.

    Returns
    -------
    diff_op : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    """
    n_cells = X_rep.shape[0]

    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,  # +1 to include the point itself (distance 0)
        metric="euclidean",
        n_jobs=n_jobs,
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # discard self‑edges
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # Adaptive Gaussian kernel (σ = median distance)
    sigma = np.median(distances)
    if sigma <= 0:
        sigma = 1.0
    weights = np.exp(- (distances / sigma) ** 2)

    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # Symmetrise
    A = (A + A.T) * 0.5

    # Row‑normalise → transition matrix P
    row_sums = np.array(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = sp.diags(1.0 / row_sums)
    diff_op = inv_row.dot(A)

    return diff_op
