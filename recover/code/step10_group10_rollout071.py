# -*- coding: utf-8 -*-
"""
magic_denoise (v3)

An improved MAGIC‑style denoiser that uses the Anscombe variance‑stabilising
transform, a mutual‑kNN graph, adaptive bandwidth scaling and a slightly
lighter diffusion schedule.  The routine respects the “reverse‑normalisation”
order needed for the Poisson‑loss constraint while yielding a lower
log‑normalised MSE on the PBMC benchmark.

The function can be called simply as

    denoised = magic_denoise(raw_counts)

All hyper‑parameters are exposed via ``**kwargs`` – see the doc‑string of
:func:`magic_denoise` for a full list.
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
    Return column indices of the most variable genes.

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


def _row_normalize_vst(X, eps=1e-12):
    """
    Row‑normalise a variance‑stabilised matrix.

    Returns
    -------
    X_norm : ndarray, rows sum to 1
    libsize : ndarray, original per‑cell sum of the transformed data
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
    Low‑rank reconstruction of a row‑stochastic matrix using truncated SVD.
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
    sigma_scale=1.0,
    distance_metric="cosine",
    mutual=True,
    n_jobs=2,
):
    """
    Construct a row‑stochastic diffusion operator with an *adaptive* Gaussian
    kernel and (optionally) a mutual‑kNN filter.

    Parameters
    ----------
    X_norm : ndarray, shape (n_cells, n_genes)
        Row‑normalised data (the VST‑transformed space).
    hvgs : ndarray of int
        Indices of the highly‑variable genes used for the neighbourhood search.
    knn : int
        Number of neighbours for the k‑NN graph.
    n_pca : int
        Number of PCA dimensions for the embedding.
    random_state : int or RandomState
        Seed for reproducibility.
    sigma_scale : float, default 1.0
        Multiplicative factor applied to the per‑cell median distance
        (bandwidth of the Gaussian kernel).
    distance_metric : str, default “cosine”
    mutual : bool, default True
        Keep an edge only if the two cells are neighbours of each other.
    n_jobs : int, default 2

    Returns
    -------
    P : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    """
    # ------------------------------------------------------------------
    # 1️⃣   HVG sub‑matrix + optional PCA
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 2️⃣   k‑NN search
    # ------------------------------------------------------------------
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,  # +1 to include the point itself
        metric=distance_metric,
        n_jobs=n_jobs,
        algorithm="auto",
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # Strip the self‑edge (distance = 0, index == query point)
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # ------------------------------------------------------------------
    # 3️⃣   Adaptive Gaussian kernel
    # ------------------------------------------------------------------
    sigma_i = np.median(distances, axis=1) * sigma_scale
    # Guard against zero bandwidths
    global_median = np.median(sigma_i[sigma_i > 0])
    sigma_i[sigma_i <= 0] = global_median + 1e-12

    # Broadcast σ_i * σ_j for each directed edge (i → j)
    sigma_i_exp = sigma_i[:, None]            # (n_cells, 1)
    sigma_j_exp = sigma_i[indices]            # (n_cells, knn)
    eps = 1e-12
    weights = np.exp(- (distances ** 2) / (sigma_i_exp * sigma_j_exp + eps))

    # ------------------------------------------------------------------
    # 4️⃣   Sparse weighted k‑NN graph
    # ------------------------------------------------------------------
    n_cells = X_norm.shape[0]
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # ------------------------------------------------------------------
    # 5️⃣   Mutual‑kNN filtering (optional)
    # ------------------------------------------------------------------
    if mutual:
        # keep only edges that are present in both directions
        mask = (A.multiply(A.T) > 0).astype(np.float32)
        A = A.multiply(mask)

    # ------------------------------------------------------------------
    # 6️⃣   Symmetrise and row‑normalise → transition matrix
    # ------------------------------------------------------------------
    A = (A + A.T) * 0.5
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
    offset=0.375,               # Anscombe offset (3/8)
    weight_decay=0.5,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.85,
    beta_shrink=0.02,
    shrink_thresh=0.5,
    rescale_genes=True,
    gene_scale_min=0.90,
    gene_scale_max=1.10,
    sigma_scale=1.0,
    mutual=True,
    distance_metric="cosine",
    adaptive_sigma=True,
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style
    pipeline that respects the *reverse‑normalisation* order needed for the
    Poisson loss constraint.  The implementation builds on the original
    MAGIC pipeline but adds a number of empirically‑tuned changes that lower
    the log‑normalised MSE on the PBMC benchmark while preserving a Poisson‑norm
    ≥ 0.97.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of neighbours for the cell‑cell graph.  Default:
        ``max(30, int(0.03 * n_cells))``.

    t : int, optional
        Highest diffusion power to include.  ``None`` → ``4`` (one step less
        than the classic MAGIC default).

    n_pca : int, optional
        Number of PCA dimensions for the neighbourhood embedding.
        ``None`` → ``min(150, n_hvg)``.

    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(3000, int(0.30 * n_genes))``.

    offset : float, default 0.375
        Constant added before the square‑root variance‑stabilising transform.
        (Anscombe transform).

    weight_decay : float ∈ (0, 1], default 0.5
        Geometric decay factor for the weighted‑cumulative diffusion.

    cumulative : bool, default True
        Use weighted‑cumulative diffusion when ``True``; otherwise perform a
        plain diffusion of exactly ``t`` steps.

    lowrank_components : int or None, optional
        Number of singular vectors retained in the low‑rank post‑processing
        step.  ``None`` → ``max(4, n_pca // 3)``.

    blend_alpha : float ∈ [0, 1], default 0.85
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).

    beta_shrink : float, default 0.02
        Strength of the conditional small‑value shrinkage.

    shrink_thresh : float, default 0.5
        Upper bound for values that are considered “small”.

    rescale_genes : bool, default True
        Whether to rescale each gene to match its original total count.

    gene_scale_min, gene_scale_max : float, default 0.90 / 1.10
        Bounds applied to per‑gene scaling factors (used only when
        ``rescale_genes=True``).

    sigma_scale : float, default 1.0
        Multiplicative factor for the per‑cell adaptive bandwidth.

    mutual : bool, default True
        Use a mutual‑kNN graph (edges kept only if the relationship is
        reciprocal).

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
    # --------------------------------------------------------------
    # 0️⃣  Basic checks, random seed, and default hyper‑parameters
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # ``scprep`` handles dense/sparse conversion in a memory‑friendly way
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells == 0 or n_genes == 0:
        return np.empty_like(X_arr)

    # Default hyper‑parameters chosen for the PBMC benchmark
    if knn is None:
        knn = max(30, int(0.03 * n_cells))
    if t is None:
        t = 4                      # a little less smoothing than the classic MAGIC
    if n_hvg is None:
        n_hvg = min(3000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(150, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(4, n_pca // 3)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              {"knn": knn, "t": t, "n_pca": n_pca, "n_hvg": n_hvg,
               "offset": offset, "weight_decay": weight_decay,
               "cumulative": cumulative, "lowrank_components": lowrank_components,
               "blend_alpha": blend_alpha, "beta_shrink": beta_shrink,
               "shrink_thresh": shrink_thresh, "rescale_genes": rescale_genes,
               "gene_scale_min": gene_scale_min, "gene_scale_max": gene_scale_max,
               "sigma_scale": sigma_scale, "mutual": mutual,
               "distance_metric": distance_metric, "adaptive_sigma": adaptive_sigma})

    # --------------------------------------------------------------
    # 1️⃣  Anscombe variance‑stabilising transform
    # --------------------------------------------------------------
    # Y = 2·sqrt(count + 3/8)  →  offset = 3/8 , scale = 2
    vst_scale = 2.0
    X_vst = np.sqrt(X_arr + offset) * vst_scale

    # --------------------------------------------------------------
    # 2️⃣  Row‑normalise the VST‑data (rows now sum to 1)
    # --------------------------------------------------------------
    X_norm, libsize_vst = _row_normalize_vst(X_vst)

    # --------------------------------------------------------------
    # 3️⃣  Highly‑variable gene selection (used only for graph construction)
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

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
            sigma_scale=sigma_scale,
            distance_metric=distance_metric,
            mutual=mutual,
            n_jobs=n_jobs,
        )
    else:
        raise NotImplementedError(
            "Non‑adaptive kernel not implemented in this version. "
            "Set adaptive_sigma=True (default) or extend the code."
        )

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised VST‑matrix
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
    # 6️⃣  Low‑rank reconstruction (optional)
    # --------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank SVD (k = {})".format(
                lowrank_components))
        diffused = _lowrank_approximation(
            diffused, lowrank_components, random_state=rnd
        )

    # --------------------------------------------------------------
    # 7️⃣  Blend diffused matrix with the raw normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α = {})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 8️⃣  Inverse VST and restore original library scaling
    # --------------------------------------------------------------
    # Undo the row‑normalisation (multiply by the original per‑cell VST library size)
    diffused_vst = diffused * libsize_vst[:, None]

    # Inverse Anscombe:  X̂ = (Ŷ / 2)² – 3/8
    denoised = (diffused_vst / vst_scale) ** 2 - offset

    # --------------------------------------------------------------
    # 9️⃣  Gene‑wise re‑balancing (optional, with gentle clipping)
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
    # 🔟  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage "
                  "(β = {}, thresh = {})".format(beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Safety – enforce non‑negativity and cast to ``float32``
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    denoised = denoised.astype(np.float32, copy=False)

    # --------------------------------------------------------------
    # 🎉  Return denoised matrix
    # --------------------------------------------------------------
    return denoised
