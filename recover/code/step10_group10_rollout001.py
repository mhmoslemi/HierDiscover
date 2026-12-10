# -*- coding: utf-8 -*-
"""
magic_denoise – an improved MAGIC‑style denoiser for scRNA‑seq count matrices.

The implementation follows the original MAGIC pipeline but
  * selects HVGs by dispersion,
  * correctly inverts the √‑transform (subtracting the offset),
  * uses tighter per‑gene rescaling,
  * adds a configurable small‑value shrinkage,
  * keeps the reverse‑normalisation order required for the Poisson constraint.

The routine returns a dense ``float32`` matrix of the same shape as the input.
"""

import numpy as np
import scipy.sparse as sp
import scprep
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import check_random_state


# ----------------------------------------------------------------------
# 1️⃣  Helper utilities (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg_by_dispersion(X_norm, n_hvg):
    """Select ``n_hvg`` highly‑variable genes using the dispersion metric.

    Parameters
    ----------
    X_norm : ndarray, shape (n_cells, n_genes)
        Row‑normalised data (already √‑transformed).
    n_hvg : int or None
        Number of genes to select.  ``None`` returns all genes.

    Returns
    -------
    hvgs : ndarray of ints, shape (n_hvg,)
    """
    n_cells, n_genes = X_norm.shape
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.arange(n_genes)

    # gene‑wise mean / variance on the normalised data
    gene_means = X_norm.mean(axis=0)
    gene_vars = X_norm.var(axis=0)

    # dispersion = variance / mean  (avoid division by zero)
    with np.errstate(divide="ignore", invalid="ignore"):
        dispersion = gene_vars / (gene_means + 1e-12)

    # Genes with zero mean get the smallest possible dispersion
    dispersion[gene_means == 0] = -np.inf

    # Pick the top‑`n_hvg` genes
    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs


def _row_normalize_sqrt(X, eps=1e-12):
    """Row‑normalise a √‑transformed matrix.

    Returns
    -------
    X_norm : ndarray (rows sum to 1)
    libsize_sqrt : ndarray, original per‑cell row sums before normalisation.
    """
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize_sqrt = row_sums.ravel()
    return X_norm, libsize_sqrt


def _weighted_cumulative_diffuse(data, P, n_iter, weight_decay=0.6):
    """Geometrically‑weighted sum of diffusion powers.

    Computes   (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   applied to *data*,
    where w_i = weight_decay ** i.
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
    """Low‑rank reconstruction of a matrix via randomized SVD.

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
    """Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < thresh the mapping  x → x²/(x+β)  is applied.  Zeros stay zero.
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
    """Rescale each gene to match its original total count,
    clipping the per‑gene scaling factor to ``[min_scale, max_scale]``."""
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
    """Construct a row‑stochastic diffusion operator with an adaptive Gaussian kernel.

    The pipeline is:
        1️⃣ HVG selection → optional PCA.
        2️⃣ k‑NN search.
        3️⃣ Per‑cell bandwidth σ_i = median distance to its neighbours.
        4️⃣ Edge weight = exp(− d² / (σ_i·σ_j)).
        5️⃣ Symmetrise & row‑normalise.

    Returns
    -------
    P : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    """
    # --------------------------------------------------------------
    # 1️⃣  HVG + optional PCA
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 2️⃣  k‑NN search
    # --------------------------------------------------------------
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,  # +1 for the cell itself
        metric=distance_metric,
        n_jobs=n_jobs,
        algorithm="auto",
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # Remove self‑edges
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # --------------------------------------------------------------
    # 3️⃣  Adaptive Gaussian kernel
    # --------------------------------------------------------------
    sigma_i = np.median(distances, axis=1)               # (n_cells,)
    global_median = np.median(sigma_i)
    sigma_i[sigma_i <= 0] = global_median + 1e-12

    sigma_i_exp = sigma_i[:, None]                      # (n_cells,1)
    sigma_j_exp = sigma_i[indices]                       # (n_cells,knn)

    eps = 1e-12
    weights = np.exp(- (distances ** 2) / (sigma_i_exp * sigma_j_exp + eps))

    # --------------------------------------------------------------
    # 4️⃣  Sparse affinity matrix (k‑NN graph)
    # --------------------------------------------------------------
    n_cells = X_norm.shape[0]
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # --------------------------------------------------------------
    # 5️⃣  Symmetrise → transition matrix
    # --------------------------------------------------------------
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
    offset=0.5,
    weight_decay=0.6,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.9,
    beta_shrink=0.005,
    shrink_thresh=0.5,
    rescale_genes=True,
    gene_scale_min=0.95,
    gene_scale_max=1.05,
    distance_metric="cosine",
    adaptive_sigma=True,
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an improved MAGIC‑style pipeline.

    The function respects the *reverse‑normalisation* order required for the
    Poisson‑loss constraint while applying a few empirically‑tuned tweaks
    (dispersion‑based HVG selection, correct inverse √‑transform, tighter
    gene‑wise rescaling, and optional small‑value shrinkage).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of neighbours for the cell‑cell graph.
        Default = ``max(30, int(0.03 * n_cells))`` (slightly denser than classic MAGIC).

    t : int, optional
        Highest diffusion power to include. ``None`` → ``5``.

    n_pca : int, optional
        Number of PCA dimensions for the neighbourhood embedding.
        ``None`` → ``min(150, n_hvg)``.

    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(3000, int(0.30 * n_genes))``.

    offset : float, default 0.5
        Constant added before the √‑variance‑stabilising transform.

    weight_decay : float ∈ (0, 1], default 0.6
        Geometric decay factor for the weighted‑cumulative diffusion.

    cumulative : bool, default True
        Use weighted‑cumulative diffusion when ``True``; otherwise perform a
        plain diffusion of exactly ``t`` steps.

    lowrank_components : int or None, optional
        Number of singular vectors retained in the low‑rank post‑processing
        step. ``None`` → ``max(4, n_pca // 2)``.

    blend_alpha : float ∈ [0, 1], default 0.9
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).

    beta_shrink : float, default 0.005
        Strength of the conditional small‑value shrinkage.

    shrink_thresh : float, default 0.5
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

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks, random seed, defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float32 – scprep handles sparse input efficiently.
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells == 0 or n_genes == 0:
        return np.empty_like(X_arr)

    # ------------------------------------------------------------------
    # Hyper‑parameter defaults (tuned for the PBMC benchmark)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.03 * n_cells))
    if t is None:
        t = 5
    if n_hvg is None:
        n_hvg = min(3000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(150, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(4, n_pca // 2)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] params:",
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
    # 3️⃣  Highly‑variable gene selection (dispersion‑based)
    # --------------------------------------------------------------
    hvgs = _select_hvg_by_dispersion(X_norm, n_hvg)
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
            distance_metric=distance_metric,
            n_jobs=n_jobs,
        )
    else:
        # Non‑adaptive kernel is not needed for the current benchmark.
        raise NotImplementedError(
            "Non‑adaptive kernel not implemented – keep adaptive_sigma=True."
        )

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised √‑matrix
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
            print("[magic_denoise] low‑rank SVD (k = {})".format(lowrank_components))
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
    # 8️⃣  Inverse √‑transform and restore original library scaling
    # --------------------------------------------------------------
    # diffused rows already sum to 1 → multiply by original √‑library size.
    sqrt_est = diffused * libsize_sqrt[:, None]
    # Inverse of sqrt(x + offset) is (sqrt_est)² - offset
    denoised = np.square(sqrt_est) - offset
    # Numerical safety – small negative values may appear after subtraction.
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 9️⃣  Gene‑wise re‑balancing (optional, with tighter clipping)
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
    # 1️⃣1️⃣  Final safety – enforce non‑negativity and dtype
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    denoised = denoised.astype(np.float32, copy=False)

    # --------------------------------------------------------------
    # 🎉  Return denoised matrix
    # --------------------------------------------------------------
    return denoised
