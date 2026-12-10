# -*- coding: utf-8 -*-
"""
magic_denoise (v3)

An improved MAGIC‑style denoising pipeline that
* follows the “reverse‑normalisation” order required for the Poisson loss,
* removes the constant offset after inverse‑transform,
* performs exact per‑gene scaling (instead of aggressive clipping),
* uses a slightly denser graph and a higher weight‑decay,
* offers a more flexible low‑rank reconstruction.

The implementation respects the original function signature and all
additional ``**kwargs`` are ignored for backward‑compatibility.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import check_random_state
from typing import Optional, Tuple


# ----------------------------------------------------------------------
# 1️⃣  Helper utilities (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X: np.ndarray, n_hvg: Optional[int]) -> np.ndarray:
    """
    Return the column indices of the most variable genes.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Any matrix – variance is computed per column.
    n_hvg : int or None
        Desired number of highly‑variable genes.  If ``None`` or out‑of‑range
        all genes are returned.

    Returns
    -------
    hvgs : np.ndarray, shape (n_hvg,)
        Column indices of selected genes.
    """
    n_cells, n_genes = X.shape
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.arange(n_genes, dtype=int)

    variances = np.var(X, axis=0)
    # np.argpartition gives the *n_hvg* largest variances (unsorted)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs.astype(int)


def _row_normalize_sqrt(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """
    Row‑normalise a √‑transformed matrix.

    Returns
    -------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Rows sum to 1.
    libsize_sqrt : np.ndarray, shape (n_cells,)
        Original per‑cell √‑library sizes (row sums before normalisation).
    """
    row_sums = X.sum(axis=1, keepdims=True)
    # Guard against division by zero
    row_sums = np.where(row_sums < eps, 1.0, row_sums)
    X_norm = X / row_sums
    libsize_sqrt = row_sums.ravel()
    return X_norm, libsize_sqrt


def _build_adaptive_transition_matrix(
    X_norm: np.ndarray,
    hvgs: np.ndarray,
    knn: int,
    n_pca: int,
    random_state,
    distance_metric: str = "cosine",
    n_jobs: int = 2,
) -> sp.csr_matrix:
    """
    Construct a row‑stochastic diffusion operator with an adaptive Gaussian
    kernel (per‑cell bandwidth).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑transformed data.
    hvgs : np.ndarray
        Indices of the highly‑variable genes used for the graph.
    knn : int
        Number of neighbours for the k‑NN graph.
    n_pca : int
        Number of dimensions for the PCA embedding that feeds the neighbour
        search.
    random_state : int, RandomState or None
        Seed for reproducibility.
    distance_metric : str
        Metric for the neighbour search (``"cosine"`` or ``"euclidean"``).
    n_jobs : int
        Number of parallel threads for neighbour search.

    Returns
    -------
    P : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    """
    # 1️⃣  HVG selection + optional PCA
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

    # Drop self‑edges (distance == 0, index == query)
    distances = distances[:, 1:]  # shape (n_cells, knn)
    indices = indices[:, 1:]

    # 3️⃣  Adaptive Gaussian kernel
    sigma_i = np.median(distances, axis=1)  # (n_cells,)
    # Guard against zero bandwidths
    global_median = np.median(sigma_i)
    sigma_i = np.where(sigma_i <= 0, global_median + 1e-12, sigma_i)

    # Broadcast σ_i and σ_j for each edge (i → j)
    sigma_i_exp = sigma_i[:, None]                 # (n_cells, 1)
    sigma_j_exp = sigma_i[indices]                # (n_cells, knn)

    eps = 1e-12
    weights = np.exp(-(distances ** 2) / (sigma_i_exp * sigma_j_exp + eps))

    # 4️⃣  Sparse affinity matrix
    n_cells = X_norm.shape[0]
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # 5️⃣  Symmetrisation (average of both directions)
    A = (A + A.T) * 0.5

    # 6️⃣  Row‑normalise → transition matrix P
    row_sums = np.asarray(A.sum(axis=1)).ravel()
    row_sums = np.where(row_sums == 0, 1.0, row_sums)
    inv_row = sp.diags(1.0 / row_sums)
    P = inv_row.dot(A)

    return P


def _weighted_cumulative_diffuse(
    data: np.ndarray,
    P: sp.csr_matrix,
    n_iter: int,
    weight_decay: float = 0.6,
) -> np.ndarray:
    """
    Compute a geometrically‑weighted sum of diffusion powers:

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   applied to *data*,

    where w_i = weight_decay ** i.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix to be diffused.
    P : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    n_iter : int
        Highest diffusion power to include.
    weight_decay : float ∈ (0, 1]
        Controls how fast the weight decays.

    Returns
    -------
    diffused : np.ndarray, same shape as ``data``.
    """
    cur = data.copy()
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = P.dot(cur)
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _plain_diffuse(data: np.ndarray, P: sp.csr_matrix, n_iter: int) -> np.ndarray:
    """
    Apply the transition matrix ``P`` exactly ``n_iter`` times:
    diffused = P^n_iter @ data
    """
    cur = data
    for _ in range(n_iter):
        cur = P.dot(cur)
    return cur


def _lowrank_approximation(
    X: np.ndarray,
    n_components: Optional[int],
    random_state=None,
) -> np.ndarray:
    """
    Low‑rank reconstruction of a row‑stochastic matrix using randomized SVD.
    Negative entries are set to zero and rows are re‑normalised.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
    n_components : int or None
        Number of singular vectors retained.
    random_state : int, RandomState or None

    Returns
    -------
    X_recon : np.ndarray, same shape as ``X``.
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

    np.maximum(X_recon, 0.0, out=X_recon)

    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1.0, row_sums)
    X_recon /= row_sums

    return X_recon


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 0.5,
) -> np.ndarray:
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


def _gene_sum_rescale_exact(
    predicted: np.ndarray,
    original: np.ndarray,
    min_scale: float = 0.9,
    max_scale: float = 1.1,
) -> np.ndarray:
    """
    Rescale each gene (column) exactly so that its total count matches the
    original column total, with optional mild clipping to avoid extreme
    amplification.

    Parameters
    ----------
    predicted : np.ndarray, shape (n_cells, n_genes)
        Denoised matrix whose gene totals are to be corrected.
    original : np.ndarray, shape (n_cells, n_genes)
        Raw count matrix (used only for the column sums).
    min_scale, max_scale : float
        Lower/upper bounds for per‑gene scaling factors.

    Returns
    -------
    corrected : np.ndarray, same shape as ``predicted``.
    """
    pred_sums = predicted.sum(axis=0)
    orig_sums = original.sum(axis=0)

    # Avoid division by zero – if a predicted column is all zeros, keep scale = 1
    scale = np.where(pred_sums > 0, orig_sums / pred_sums, 1.0)

    # Mild clipping to keep the scaling factor stable
    scale = np.clip(scale, min_scale, max_scale)

    return predicted * scale


# ----------------------------------------------------------------------
# 2️⃣   Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: Optional[int] = None,
    t: Optional[int] = None,
    n_pca: Optional[int] = None,
    n_hvg: Optional[int] = None,
    offset: float = 0.5,
    weight_decay: float = 0.8,
    cumulative: bool = False,
    lowrank_components: Optional[int] = None,
    blend_alpha: float = 0.85,
    beta_shrink: float = 0.01,
    shrink_thresh: float = 0.5,
    rescale_genes: bool = True,
    gene_scale_min: float = 0.9,
    gene_scale_max: float = 1.1,
    distance_metric: str = "cosine",
    adaptive_sigma: bool = True,
    random_state=None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style pipeline that
    respects the *reverse‑normalisation* order required for the Poisson
    constraint and incorporates several empirically‑tuned refinements.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of neighbours for the cell‑cell graph.  Default:
        ``max(30, int(0.03 * n_cells))`` (a slightly denser graph than the
        classic implementation).

    t : int, optional
        Number of diffusion steps. ``None`` → ``3`` (a modest amount of
        smoothing).

    n_pca : int, optional
        Number of PCA dimensions for the neighbourhood embedding.
        ``None`` → ``min(150, n_hvg)``.

    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(4000, int(0.40 * n_genes))``.

    offset : float, default 0.5
        Constant added before the square‑root variance‑stabilising transform.

    weight_decay : float ∈ (0, 1], default 0.8
        Geometric decay factor for the weighted‑cumulative diffusion
        (used only when ``cumulative=True``).

    cumulative : bool, default False
        If ``True`` use the weighted‑cumulative diffusion; otherwise perform
        a plain diffusion of exactly ``t`` steps.

    lowrank_components : int or None, optional
        Number of singular vectors retained in the low‑rank post‑processing
        step.  ``None`` → ``max(5, n_pca // 3)``.

    blend_alpha : float ∈ [0, 1], default 0.85
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).

    beta_shrink : float, default 0.01
        Strength of the conditional small‑value shrinkage.

    shrink_thresh : float, default 0.5
        Upper bound for values that are considered “small”.

    rescale_genes : bool, default True
        Whether to rescale each gene to match its original total count.

    gene_scale_min, gene_scale_max : float, default 0.9 / 1.1
        Gentle clipping bounds for the per‑gene scaling factors (used only
        when ``rescale_genes=True``).

    distance_metric : str, default ``"cosine"``
        Metric for the neighbour search (``"euclidean"`` or ``"cosine"``).

    adaptive_sigma : bool, default True
        Use per‑cell adaptive bandwidth when constructing the transition
        matrix.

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
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks, random seed, and defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float32 – scprep handles sparse input efficiently
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells == 0 or n_genes == 0:
        return np.empty_like(X_arr)

    # ----- Hyper‑parameter defaults tailored to PBMC ----------------
    if knn is None:
        knn = max(30, int(0.03 * n_cells))
    if t is None:
        t = 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.40 * n_genes))
    if n_pca is None:
        n_pca = min(150, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(5, n_pca // 3)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              {"knn": knn, "t": t, "n_pca": n_pca, "n_hvg": n_hvg,
               "offset": offset, "weight_decay": weight_decay,
               "cumulative": cumulative, "lowrank_components": lowrank_components,
               "blend_alpha": blend_alpha, "beta_shrink": beta_shrink,
               "shrink_thresh": shrink_thresh, "rescale_genes": rescale_genes,
               "gene_scale_min": gene_scale_min, "gene_scale_max": gene_scale_max,
               "distance_metric": distance_metric, "adaptive_sigma": adaptive_sigma})

    # --------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform (adds small offset)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)

    # --------------------------------------------------------------
    # 2️⃣  Row‑normalise the √‑data (rows now sum to 1)
    # --------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # --------------------------------------------------------------
    # 3️⃣  Highly‑variable gene selection (used only for graph construction)
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG count:", hvgs.size)

    # --------------------------------------------------------------
    # 4️⃣  Build the cell‑cell transition matrix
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
        # Non‑adaptive path is rarely needed – raise informative error.
        raise NotImplementedError(
            "Non‑adaptive kernel not implemented in this version. "
            "Set adaptive_sigma=True (default) or extend the code."
        )

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the whole normalised √‑matrix
    # --------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _weighted_cumulative_diffuse(
                X_norm, P, n_iter=t, weight_decay=weight_decay
            )
        else:
            diffused = _plain_diffuse(X_norm, P, n_iter=t)
    else:
        diffused = X_norm.copy()

    # --------------------------------------------------------------
    # 6️⃣  Low‑rank reconstruction (optional)
    # --------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank SVD (k = {})".format(lowrank_components))
        diffused = _lowrank_approximation(diffused, lowrank_components, random_state=rnd)

    # --------------------------------------------------------------
    # 7️⃣  Blend diffused matrix with the raw normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α = {})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 8️⃣  Inverse √‑transform and offset correction
    # --------------------------------------------------------------
    # Undo the row‑normalisation and the square‑root transform
    #   diffused   → (row‑stochastic) → sqrt‑scaled counts
    #   * libsize_sqrt → back to √‑scaled counts
    #   **2   → back to count‑scale (+ offset)
    denoised = np.square(diffused) * libsize_sqrt[:, None] - offset

    # Ensure strict positivity (required for the Poisson NLL)
    eps = 1e-6
    np.maximum(denoised, eps, out=denoised)

    # --------------------------------------------------------------
    # 9️⃣  Gene‑wise exact re‑balancing (optional, with mild clipping)
    # --------------------------------------------------------------
    if rescale_genes:
        if verbose:
            print("[magic_denoise] exact gene‑wise rescaling (clip [{}, {}])".format(
                gene_scale_min, gene_scale_max))
        denoised = _gene_sum_rescale_exact(
            denoised, X_arr, min_scale=gene_scale_min, max_scale=gene_scale_max
        )

    # --------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β = {}, thresh = {})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(denoised, beta_shrink, thresh=shrink_thresh)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Final safety – enforce non‑negativity and cast to ``float32``
    # --------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)
    denoised = denoised.astype(np.float32, copy=False)

    if verbose:
        print("[magic_denoise] finished – returning denoised matrix")
    return denoised
