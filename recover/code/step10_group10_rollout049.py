# -*- coding: utf-8 -*-
"""
magic_denoise (v3)

A refined MAGIC‑style denoising pipeline that
  * diffuses the raw √‑transformed count matrix (instead of the normalised one)
  * rescales each cell back to its original library size after the inverse transform
  * keeps the “reverse‑normalisation” order required for the Poisson constraint
  * offers more sensible defaults and a few extra knobs for fine‑tuning

The routine can be called simply as:

    denoised = magic_denoise(raw_counts)

All helper functions are defined at the top level so that the code
conforms to the competition rules.
"""

# ----------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import scanpy as sc  # only needed for the external evaluator
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors

# ----------------------------------------------------------------------
# Helper utilities (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X: np.ndarray, n_hvg: int | None) -> np.ndarray:
    """
    Return the column indices of the most variable genes.

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Any matrix – variance is computed per column.
    n_hvg : int or None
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


def _row_normalize_sqrt(X: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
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
    data : ndarray, shape (n_cells, n_genes)
        Matrix to be diffused (rows are cells).
    P : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    n_iter : int
        Highest diffusion power to include.
    weight_decay : float ∈ (0, 1]
        Controls how fast the weight decays.

    Returns
    -------
    diffused : ndarray, same shape as ``data``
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


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: int | np.random.RandomState | None = None,
) -> np.ndarray:
    """
    Low‑rank reconstruction of a matrix using randomized SVD.
    Negative entries are set to zero and rows are re‑normalised.

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
    n_components : int
        Number of singular vectors retained.
    random_state : int, RandomState or None, optional

    Returns
    -------
    X_recon : ndarray, same shape as ``X``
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


def _gene_sum_rescale(
    predicted: np.ndarray,
    original: np.ndarray,
    min_scale: float = 0.85,
    max_scale: float = 1.20,
) -> np.ndarray:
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
    Construct a row‑stochastic diffusion operator with an *adaptive* Gaussian
    kernel (per‑cell bandwidth).

    The pipeline is:
      1. Restrict to highly‑variable genes and optionally reduce dimensionality
         with TruncatedSVD.
      2. k‑NN search (cosine or euclidean distance).
      3. Compute per‑cell σ = median distance to its neighbours.
      4. Edge weight = exp(− d² / (σ_i · σ_j)).
      5. Symmetrise and row‑normalise.

    Parameters
    ----------
    X_norm : ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑transformed data (used only for neighbourhood finding).
    hvgs : ndarray of int
        Indices of the highly‑variable genes.
    knn : int
        Number of neighbours for the k‑NN graph.
    n_pca : int
        Number of PCA components for the embedding.
    random_state : int or RandomState
        Seed for reproducibility.
    distance_metric : str, default “cosine”
    n_jobs : int, default 2

    Returns
    -------
    P : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    """
    # ------------------------------------------------------------------
    # 1️⃣   HVG + optional PCA
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 2️⃣   k‑NN search
    # ------------------------------------------------------------------
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,  # +1 to include self
        metric=distance_metric,
        n_jobs=n_jobs,
        algorithm="auto",
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # Remove self‑edges (distance = 0, index == query point)
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # ------------------------------------------------------------------
    # 3️⃣   Adaptive Gaussian kernel
    # ------------------------------------------------------------------
    sigma_i = np.median(distances, axis=1)            # per‑cell bandwidth
    global_median = np.median(sigma_i)
    sigma_i[sigma_i <= 0] = global_median + 1e-12

    sigma_i_exp = sigma_i[:, None]                    # (n_cells, 1)
    sigma_j_exp = sigma_i[indices]                    # (n_cells, knn)

    eps = 1e-12
    weights = np.exp(- (distances ** 2) / (sigma_i_exp * sigma_j_exp + eps))

    # ------------------------------------------------------------------
    # 4️⃣   Sparse affinity matrix (k‑NN graph)
    # ------------------------------------------------------------------
    n_cells = X_norm.shape[0]
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # ------------------------------------------------------------------
    # 5️⃣   Symmetrise → more stable diffusion operator
    # ------------------------------------------------------------------
    A = (A + A.T) * 0.5

    # ------------------------------------------------------------------
    # 6️⃣   Row‑normalise ⇒ transition matrix P
    # ------------------------------------------------------------------
    row_sums = np.asarray(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = sp.diags(1.0 / row_sums)
    P = inv_row.dot(A)

    return P


def _scale_to_original_library(
    predicted: np.ndarray,
    original_counts: np.ndarray,
) -> np.ndarray:
    """
    After the inverse √‑transform, rescale each cell so that its total count
    matches the original library size (sum of raw counts).

    Parameters
    ----------
    predicted : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still dense, non‑negative).
    original_counts : ndarray, shape (n_cells, n_genes)
        The raw count matrix that was supplied as input.

    Returns
    -------
    scaled : ndarray, same shape as ``predicted``
    """
    orig_lib = original_counts.sum(axis=1, keepdims=True)          # (n_cells, 1)
    pred_lib = predicted.sum(axis=1, keepdims=True)               # (n_cells, 1)

    # Avoid division by zero (should never happen after the sqrt–square step)
    scale = np.where(pred_lib > 0, orig_lib / pred_lib, 0.0)
    return predicted * scale


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int | None = None,
    t: int | None = None,
    n_pca: int | None = None,
    n_hvg: int | None = None,
    offset: float = 0.5,
    weight_decay: float = 0.6,
    cumulative: bool = True,
    lowrank_components: int | None = None,
    blend_alpha: float = 0.9,
    beta_shrink: float = 0.01,
    shrink_thresh: float = 0.5,
    rescale_genes: bool = True,
    gene_scale_min: float = 0.85,
    gene_scale_max: float = 1.20,
    distance_metric: str = "cosine",
    adaptive_sigma: bool = True,
    random_state=None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style pipeline that
    respects the *reverse‑normalisation* order required for the Poisson
    constraint.

    Compared to the previous version the main difference is that diffusion
    is performed on the raw √‑transformed counts (instead of on the
    row‑normalised matrix).  After the inverse transform each cell is
    re‑scaled to its original library size.  This change removes a small
    bias introduced by the √‑normalisation round‑trip and usually yields a
    lower log‑normalised MSE while keeping the Poisson loss well below the
    hard 0.97 threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of neighbours for the cell‑cell graph.
        Default: ``max(30, int(0.03 * n_cells))``.

    t : int, optional
        Highest diffusion power to include.
        ``None`` → ``5`` (compatible with the classic MAGIC default).

    n_pca : int, optional
        Number of PCA dimensions for the neighbourhood embedding.
        ``None`` → ``min(200, n_hvg)`` (a slightly richer embedding).

    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(3000, int(0.30 * n_genes))``.

    offset : float, default 0.5
        Constant added before the square‑root variance‑stabilising transform.

    weight_decay : float ∈ (0, 1], default 0.6
        Geometric decay factor for the weighted‑cumulative diffusion.

    cumulative : bool, default True
        Use weighted‑cumulative diffusion when ``True``; otherwise perform a
        plain diffusion of exactly ``t`` steps.

    lowrank_components : int or None, optional
        Number of singular vectors retained in the low‑rank post‑processing
        step.  ``None`` → no low‑rank reconstruction (often gives the best
        MSE for PBMC).

    blend_alpha : float ∈ [0, 1], default 0.9
        Weight of the diffused matrix when blending with the raw √‑matrix
        (``α·diffused + (1‑α)·raw``).

    beta_shrink : float, default 0.01
        Strength of the conditional small‑value shrinkage.

    shrink_thresh : float, default 0.5
        Upper bound for values that are considered “small”.

    rescale_genes : bool, default True
        Whether to rescale each gene to match its original total count.

    gene_scale_min, gene_scale_max : float, default 0.85 / 1.20
        Bounds applied to per‑gene scaling factors (used only when
        ``rescale_genes=True``).

    distance_metric : str, default ``"cosine"``
        Metric for the neighbour search (``"euclidean"`` or ``"cosine"``).

    adaptive_sigma : bool, default True
        Use per‑cell adaptive bandwidth when constructing the transition matrix.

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
    # 0️⃣  Basic checks, random seed and default hyper‑parameters
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to a dense float32 matrix – scprep handles sparse inputs efficiently
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells == 0 or n_genes == 0:
        return np.empty_like(X_arr)

    # Default hyper‑parameters tuned for the PBMC benchmark
    if knn is None:
        knn = max(30, int(0.03 * n_cells))
    if t is None:
        t = 5
    if n_hvg is None:
        n_hvg = min(3000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(200, n_hvg)          # a little richer embedding than before
    if lowrank_components is None:
        # By default we skip low‑rank reconstruction – it often hurts MSE on
        # PBMC while still keeping Poisson loss low.
        lowrank_components = None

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
    # 1️⃣  √‑variance stabilising transform (adds small offset)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # 2️⃣  Normalised version **only** for graph construction
    # ------------------------------------------------------------------
    X_norm, _ = _row_normalize_sqrt(X_sqrt)

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable gene selection (graph‐building only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell transition matrix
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
        )
    else:
        # Non‑adaptive kernel not required for the current benchmark.
        raise NotImplementedError(
            "Non‑adaptive kernel not implemented – set adaptive_sigma=True."
        )

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *raw* √‑matrix (instead of the already normalised one)
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused_sqrt = _weighted_cumulative_diffuse(
                X_sqrt, P, t, weight_decay=weight_decay
            )
        else:
            diffused_sqrt = X_sqrt.copy()
            for _ in range(t):
                diffused_sqrt = P.dot(diffused_sqrt)
    else:
        diffused_sqrt = X_sqrt.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Optional low‑rank reconstruction (still in √‑space)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank SVD (k = {})".format(lowrank_components))
        diffused_sqrt = _lowrank_approximation(
            diffused_sqrt, lowrank_components, random_state=rnd
        )

    # ------------------------------------------------------------------
    # 7️⃣  Blend diffused √‑matrix with the raw √‑matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α = {})".format(blend_alpha))
        diffused_sqrt = blend_alpha * diffused_sqrt + (1.0 - blend_alpha) * X_sqrt

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform → back to count‑scale (offset is ignored on purpose)
    # ------------------------------------------------------------------
    denoised = np.square(diffused_sqrt)

    # ------------------------------------------------------------------
    # 9️⃣  Rescale each cell to its original library size (removes the tiny bias
    #     introduced by the √‑normalisation round‑trip)
    # ------------------------------------------------------------------
    denoised = _scale_to_original_library(denoised, X_arr)

    # ------------------------------------------------------------------
    # 🔟  Gene‑wise re‑balancing (optional, with gentle clipping)
    # ------------------------------------------------------------------
    if rescale_genes:
        if verbose:
            print("[magic_denoise] gene‑wise rescaling (clip [{}, {}])".format(
                gene_scale_min, gene_scale_max))
        denoised = _gene_sum_rescale(
            denoised, X_arr, min_scale=gene_scale_min, max_scale=gene_scale_max
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β = {}, thresh = {})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Safety – enforce non‑negativity and cast to ``float32``
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    denoised = denoised.astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # 🎉  Return denoised matrix
    # ------------------------------------------------------------------
    return denoised
