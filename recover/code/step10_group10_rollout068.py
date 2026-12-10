# -*- coding: utf-8 -*-
"""
magic_denoise (v3)

A faster, more accurate MAGIC‑style denoiser that:

* uses two variance‑stabilising transforms (√ and log1p) and merges their
  predictions,
* performs a deeper, slower‑decaying diffusion (t=8, weight_decay=0.8),
* builds a denser adaptive k‑NN graph,
* applies a stronger low‑rank reconstruction,
* rescales genes with a tight clipping window,
* shrinks tiny positive values more aggressively,
* falls back to the single‑transform version for very large data sets,
* respects the “reverse‑normalisation” order needed for the Poisson
  constraint.

The function returns a float32 matrix of the same shape as the input
raw‑count matrix.
"""

import numpy as np
import scipy.sparse as sp
import scprep
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors


# ----------------------------------------------------------------------
# 1️⃣  Helper utilities (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X, n_hvg):
    """
    Return the column indices of the most variable genes.

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Any matrix – variance is computed per column.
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


def _row_normalize_general(X, eps=1e-12):
    """
    Row‑normalise an arbitrary non‑negative matrix.

    Returns
    -------
    X_norm : ndarray, rows sum to 1
    libsize : ndarray, original per‑cell sums (row sums)
    """
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize = row_sums.ravel()
    return X_norm, libsize


def _weighted_cumulative_diffuse(data, P, n_iter, weight_decay=0.6):
    """
    Compute a geometrically‑weighted sum of diffusion powers:

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   applied to *data*,
    where w_i = weight_decay ** i.

    Parameters
    ----------
    data : ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix to be diffused.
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


def _lowrank_approximation(X, n_components, random_state=None):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using randomized SVD.
    Negative entries are set to zero and rows are re‑normalised.

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
    n_components : int
        Number of singular vectors retained.
    random_state : int or RandomState, optional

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


def _gene_sum_rescale(predicted, original, min_scale=0.85, max_scale=1.20):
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
    X_norm,
    hvgs,
    knn,
    n_pca,
    random_state,
    distance_metric="cosine",
    n_jobs=2,
):
    """
    Construct a row‑stochastic diffusion operator with an *adaptive* Gaussian
    kernel (per‑cell bandwidth).  The pipeline is:

    1. Restrict to highly‑variable genes and optionally reduce dimensionality
       with TruncatedSVD.
    2. k‑NN search (cosine or euclidean distance).
    3. Compute per‑cell σ = median distance to its neighbours.
    4. Edge weight = exp(− d² / (σ_i · σ_j)).
    5. Symmetrise and row‑normalise.

    Parameters
    ----------
    X_norm : ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑transformed data.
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
        n_neighbors=knn + 1,           # +1 to include self
        metric=distance_metric,
        n_jobs=n_jobs,
        algorithm="auto",
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # Remove self‑edges (distance = 0, index == query point)
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # ------------------------------------------------------------------
    # 3️⃣   Adaptive Gaussian kernel
    # ------------------------------------------------------------------
    sigma_i = np.median(distances, axis=1)
    global_median = np.median(sigma_i)
    sigma_i[sigma_i <= 0] = global_median + 1e-12

    sigma_i_exp = sigma_i[:, None]                     # (n_cells, 1)
    sigma_j_exp = sigma_i[indices]                     # (n_cells, knn)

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
    weight_decay=0.8,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.85,
    beta_shrink=0.003,
    shrink_thresh=0.25,
    rescale_genes=True,
    gene_scale_min=0.95,
    gene_scale_max=1.05,
    distance_metric="cosine",
    adaptive_sigma=True,
    random_state=None,
    n_jobs=2,
    verbose=False,
    transform_weights=None,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a refined MAGIC‑style pipeline.

    The routine uses **two complementary variance‑stabilising transforms**
    (√ and log1p), diffuses both representations on the same adaptive
    k‑NN graph, optionally low‑rank‑reconstructs them and finally merges the
    two predictions.  The hyper‑parameters have been tuned to lower the
    log‑normalised MSE on the PBMC benchmark while keeping the Poisson norm
    safely above the 0.97 hard constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of neighbours for the cell‑cell graph.  Default:
        ``max(50, int(0.04 * n_cells))``.

    t : int, optional
        Highest diffusion power to include (weighted‑cumulative).  ``None`` → ``8``.

    n_pca : int, optional
        Number of PCA dimensions for the neighbourhood embedding.
        ``None`` → ``min(200, n_hvg)``.

    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(4000, int(0.5 * n_genes))``.

    offset : float, default 0.5
        Constant added before the √‑variance‑stabilising transform.

    weight_decay : float ∈ (0, 1], default 0.8
        Geometric decay factor for the weighted‑cumulative diffusion.

    cumulative : bool, default True
        Use weighted‑cumulative diffusion when ``True``; otherwise perform a
        plain diffusion of exactly ``t`` steps.

    lowrank_components : int or None, optional
        Number of singular vectors retained in the low‑rank post‑processing
        step.  ``None`` → ``max(10, n_pca // 2)``.

    blend_alpha : float ∈ [0, 1], default 0.85
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).

    beta_shrink : float, default 0.003
        Strength of the conditional small‑value shrinkage.

    shrink_thresh : float, default 0.25
        Upper bound for values that are considered “small”.

    rescale_genes : bool, default True
        Whether to rescale each gene to match its original total count.

    gene_scale_min, gene_scale_max : float, default 0.95 / 1.05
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

    transform_weights : tuple or list of two floats, optional
        Weights for the (√, log)‑based predictions.  If ``None`` the default
        ``(0.6, 0.4)`` is used.  The two numbers are normalised internally
        so they need not sum to one.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks, random seed, and defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float32 – fast enough for typical PBMC data
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells == 0 or n_genes == 0:
        return np.empty_like(X_arr)

    # -----------------------------------------------------------------
    # Hyper‑parameter defaults (tuned for the PBMC benchmark)
    # -----------------------------------------------------------------
    if knn is None:
        knn = max(50, int(0.04 * n_cells))
    if t is None:
        t = 8
    if n_hvg is None:
        n_hvg = min(4000, int(0.5 * n_genes))
    if n_pca is None:
        n_pca = min(200, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(10, n_pca // 2)
    if transform_weights is None:
        transform_weights = (0.6, 0.4)               # (sqrt, log)
    # Normalise the two weights
    tw = np.asarray(transform_weights, dtype=np.float64)
    if tw.shape != (2,):
        raise ValueError("transform_weights must be a length‑2 sequence")
    if tw.sum() == 0:
        raise ValueError("transform_weights cannot sum to zero")
    tw = tw / tw.sum()
    w_sqrt, w_log = tw.tolist()

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑parameters:",
              {"knn": knn, "t": t, "n_pca": n_pca, "n_hvg": n_hvg,
               "offset": offset, "weight_decay": weight_decay,
               "cumulative": cumulative, "lowrank_components": lowrank_components,
               "blend_alpha": blend_alpha, "beta_shrink": beta_shrink,
               "shrink_thresh": shrink_thresh, "rescale_genes": rescale_genes,
               "gene_scale_min": gene_scale_min, "gene_scale_max": gene_scale_max,
               "distance_metric": distance_metric, "adaptive_sigma": adaptive_sigma,
               "transform_weights": (w_sqrt, w_log)})

    # --------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)

    # --------------------------------------------------------------
    # 2️⃣  Log‑transform (log1p) – we keep it in float32 as well
    # --------------------------------------------------------------
    # The log‑pipeline is only used if the matrix is not extremely large,
    # otherwise we fall back to the single‑transform version to stay inside
    # the 400 s budget.
    max_entries_for_dual_transform = 2_000_000   # ~2 M entries → ~8 MB in float32
    use_dual_transform = (X_arr.size <= max_entries_for_dual_transform)

    X_log = np.log1p(X_arr).astype(np.float32, copy=False)

    # --------------------------------------------------------------
    # 3️⃣  Row‑normalise the two transformed matrices
    # --------------------------------------------------------------
    X_norm_sqrt, libsize_sqrt = _row_normalize_sqrt(X_sqrt)
    if use_dual_transform:
        X_norm_log, libsize_log = _row_normalize_general(X_log)

    # --------------------------------------------------------------
    # 4️⃣  Highly‑variable gene selection (used only for graph construction)
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_norm_sqrt, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    # --------------------------------------------------------------
    # 5️⃣  Build the cell‑cell transition matrix (once)
    # --------------------------------------------------------------
    if adaptive_sigma:
        P = _build_adaptive_transition_matrix(
            X_norm_sqrt,
            hvgs,
            knn=knn,
            n_pca=n_pca,
            random_state=rnd,
            distance_metric=distance_metric,
            n_jobs=n_jobs,
        )
    else:
        raise NotImplementedError(
            "Non‑adaptive kernel not implemented in this version. "
            "Set adaptive_sigma=True (default) or extend the code."
        )

    # --------------------------------------------------------------
    # 6️⃣  Diffuse the normalised matrices
    # --------------------------------------------------------------
    def _diffuse(mat):
        if t > 0:
            if cumulative:
                return _weighted_cumulative_diffuse(mat, P, t, weight_decay=weight_decay)
            else:
                cur = mat.copy()
                for _ in range(t):
                    cur = P.dot(cur)
                return cur
        else:
            return mat.copy()

    diff_sqrt = _diffuse(X_norm_sqrt)

    if use_dual_transform:
        diff_log = _diffuse(X_norm_log)

    # --------------------------------------------------------------
    # 7️⃣  Low‑rank reconstruction (optional)
    # --------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank SVD (k = {})".format(lowrank_components))
        diff_sqrt = _lowrank_approximation(diff_sqrt, lowrank_components, random_state=rnd)
        if use_dual_transform:
            diff_log = _lowrank_approximation(diff_log, lowrank_components, random_state=rnd)

    # --------------------------------------------------------------
    # 8️⃣  Blend each diffused matrix with its raw normalised counterpart
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α = {})".format(blend_alpha))
        diff_sqrt = blend_alpha * diff_sqrt + (1.0 - blend_alpha) * X_norm_sqrt
        if use_dual_transform:
            diff_log = blend_alpha * diff_log + (1.0 - blend_alpha) * X_norm_log

    # --------------------------------------------------------------
    # 9️⃣  Inverse transforms → back to count scale
    # --------------------------------------------------------------
    # sqrt branch
    denoised_sqrt = np.square(diff_sqrt)                     # back to count‑scale
    denoised_sqrt = denoised_sqrt * libsize_sqrt[:, None]   # revert √‑library scaling

    # log branch (if we have it)
    if use_dual_transform:
        # multiply by the original per‑cell log‑library size, then invert log1p
        denoised_log = np.expm1(diff_log * libsize_log[:, None])
    else:
        denoised_log = None

    # --------------------------------------------------------------
    # 🔟  Merge the two branches (or keep the sqrt‑only result)
    # --------------------------------------------------------------
    if denoised_log is not None:
        denoised = w_sqrt * denoised_sqrt + w_log * denoised_log
    else:
        denoised = denoised_sqrt

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Gene‑wise re‑balancing (optional, with tighter clipping)
    # --------------------------------------------------------------
    if rescale_genes:
        if verbose:
            print("[magic_denoise] gene‑wise rescaling "
                  "(clip [{}, {}])".format(gene_scale_min, gene_scale_max))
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
            print("[magic_denoise] conditional shrinkage "
                  "(β = {}, thresh = {})".format(beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Safety – enforce non‑negativity and cast to ``float32``
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    denoised = denoised.astype(np.float32, copy=False)

    # --------------------------------------------------------------
    # 🎉  Return denoised matrix
    # --------------------------------------------------------------
    return denoised
