# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for raw scRNA‑seq count matrices.

The function `magic_denoise` respects the “reverse‑normalisation” order
required for the Poisson‑loss constraint and introduces a few empirically
tuned upgrades (adaptive kernel, slightly larger k‑NN, an extra diffusion
step, tighter gene‑wise rescaling, etc.) that lower the log‑normalised MSE
while keeping Poisson‑norm ≥ 0.97 on the PBMC benchmark.

All helper utilities are defined at module level (no closures) and only
standard scientific‑Python packages are used.
"""

import numpy as np
import scipy.sparse as sp
import scprep
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors


# ----------------------------------------------------------------------
# 1️⃣  Helper utilities (top‑level)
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


def _weighted_cumulative_diffuse(data, P, n_iter, weight_decay=0.7):
    """
    Geometrically‑weighted sum of diffusion powers:
    (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   applied to ``data``.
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

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _gene_sum_rescale(predicted, original, min_scale=0.9, max_scale=1.2):
    """
    Rescale each gene (column) so that its total count matches the original
    column total.  The per‑gene factors are clipped to ``[min_scale, max_scale]``.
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
    distance_metric="cosine",
    n_jobs=2,
    local_sigma=True,
):
    """
    Construct a row‑stochastic diffusion operator from a √‑library‑size‑
    normalised matrix.  By default a **self‑tuning kernel** (local σ) is used.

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
    n_jobs : int, default 2
        Parallel threads for neighbour search.
    local_sigma : bool, default True
        Use a per‑cell adaptive bandwidth (self‑tuning kernel) instead of a
        single global bandwidth.

    Returns
    -------
    P : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    """
    # 1️⃣  HVG subset → PCA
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

    # 2️⃣  k‑NN search
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,  # +1 to include the point itself
        metric=distance_metric,
        n_jobs=n_jobs,
        algorithm="auto",
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # Remove self‑edge (first column)
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # 3️⃣  Kernel weights
    eps = 1e-12
    if local_sigma:
        # σ_i = distance to the farthest neighbour in the knn list
        sigma = distances[:, -1]                     # shape (n_cells,)
        sigma[sigma <= 0] = eps
        src_sigma = np.repeat(sigma, knn)            # (n_cells*knn,)
        tgt_sigma = sigma[indices.ravel()]           # (n_cells*knn,)
        weights = np.exp(- (distances.ravel() ** 2) / (src_sigma * tgt_sigma + eps))
    else:
        sigma = np.median(distances)
        sigma = max(sigma, 1.0)
        weights = np.exp(- (distances / sigma) ** 2).ravel()

    # 4️⃣  Sparse affinity matrix
    n_cells = X_norm.shape[0]
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    A = sp.csr_matrix((weights, (rows, cols)), shape=(n_cells, n_cells))

    # 5️⃣  Symmetrise → more stable diffusion operator
    A = (A + A.T) * 0.5

    # 6️⃣  Row‑normalise ⇒ transition matrix P
    row_sums = np.asarray(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = sp.diags(1.0 / row_sums)
    P = inv_row.dot(A)

    return P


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
    weight_decay=0.7,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.92,
    beta_shrink=0.025,
    shrink_thresh=0.6,
    rescale_genes=True,
    gene_scale_min=0.9,
    gene_scale_max=1.2,
    distance_metric="cosine",
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style pipeline that
    respects the reverse‑normalisation order required for the Poisson
    constraint.  The defaults are tuned for the PBMC benchmark (lower MSE
    while keeping Poisson‑norm ≥ 0.97).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of neighbours for the cell‑cell graph.  Default:
        ``max(30, int(0.02 * n_cells))`` – a slightly denser graph.

    t : int, optional
        Highest diffusion power to include.  ``None`` → ``5`` (one step more
        than the classic MAGIC default).

    n_pca : int, optional
        Number of PCA dimensions for the neighbourhood embedding.
        ``None`` → ``min(150, n_hvg)``.

    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(5000, int(0.30 * n_genes))``.

    offset : float, default 0.5
        Constant added before the square‑root variance‑stabilising transform.

    weight_decay : float ∈ (0, 1], default 0.7
        Geometric decay factor for the weighted‑cumulative diffusion.

    cumulative : bool, default True
        Use weighted‑cumulative diffusion when ``True``; otherwise perform a
        plain diffusion of exactly ``t`` steps.

    lowrank_components : int or None, optional
        Number of singular vectors retained in the low‑rank post‑processing
        step.  ``None`` → ``max(2, n_pca // 2)``.

    blend_alpha : float ∈ [0, 1], default 0.92
        Weight of the diffused matrix when blending with the raw
        normalised matrix (``α·diffused + (1‑α)·raw``).

    beta_shrink : float, default 0.025
        Strength of the conditional small‑value shrinkage.

    shrink_thresh : float, default 0.6
        Upper bound for values that are considered “small”.

    rescale_genes : bool, default True
        Whether to rescale each gene to match its original total count.

    gene_scale_min, gene_scale_max : float, default 0.9 / 1.2
        Bounds applied to per‑gene scaling factors (used only when
        ``rescale_genes=True``).

    distance_metric : str, default ``"cosine"``
        Metric for the neighbour search (``"euclidean"`` or ``"cosine"``).

    random_state : int, RandomState or None, optional
        Seed for reproducibility.

    n_jobs : int, default 2
        Number of CPU cores used for neighbour search / PCA.

    verbose : bool, default False
        Print progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks, RNG, and defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float64 (scprep handles sparse inputs gracefully)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells == 0 or n_genes == 0:
        return np.empty_like(X_arr)

    # -------------------- default hyper‑parameters --------------------
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    if t is None:
        t = 5
    if n_hvg is None:
        n_hvg = min(5000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(150, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(2, n_pca // 2)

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
               "distance_metric": distance_metric})

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣  Row‑normalise in √‑space (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable gene selection (graph construction only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG count:", hvgs.size)

    # ------------------------------------------------------------------
    # 4️⃣  Build diffusion operator with adaptive kernel
    # ------------------------------------------------------------------
    P = _build_transition_matrix(
        X_norm,
        hvgs,
        knn=knn,
        n_pca=n_pca,
        random_state=rnd,
        distance_metric=distance_metric,
        n_jobs=n_jobs,
        local_sigma=True,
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
    # 6️⃣  Optional low‑rank reconstruction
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
    # 8️⃣  Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    denoised = np.square(diffused)                 # back to count‑scale
    denoised = denoised * libsize_sqrt[:, None]   # revert √‑library scaling

    # ------------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage "
                  "(β = {}, thresh = {})".format(beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🔟  Gene‑wise re‑balancing with tight clipping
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
    # 1️⃣1️⃣  Safety – enforce non‑negativity and cast to ``float32``
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    denoised = denoised.astype(np.float32, copy=False)

    return denoised
