# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq (PBMC benchmark)

The implementation follows the original pipeline but introduces a
dispersion‑based HVG selector, tighter gene‑wise rescaling,
global count‑sum normalisation and a few hyper‑parameter tweaks that
lower the log‑normalised MSE while preserving a Poisson‑norm ≥ 0.97.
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


def _select_hvg_dispersion(counts, n_hvg):
    """
    Select highly‑variable genes using a dispersion‑vs‑mean approach
    (similar to Scanpy’s “highly_variable_genes”).

    Parameters
    ----------
    counts : ndarray, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse, will be converted to dense).
    n_hvg : int
        Desired number of genes.

    Returns
    -------
    hvgs : ndarray of int, shape (min(n_hvg, n_genes),)
    """
    # Guard against trivial requests
    n_cells, n_genes = counts.shape
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.arange(n_genes)

    # Work on dense float for speed
    X = scprep.utils.toarray(counts, dtype=np.float64, copy=False)

    # Gene‑wise mean / variance on raw counts (not sqrt‑transformed)
    mu = X.mean(axis=0)
    var = X.var(axis=0)

    # Dispersion = variance / mean, safe‑guard against divide‑by‑zero
    eps = 1e-12
    dispersion = np.zeros_like(mu, dtype=np.float64)
    nonzero = mu > eps
    dispersion[nonzero] = var[nonzero] / mu[nonzero]

    # Log‑transform both axes
    log_mu = np.log10(mu + eps)
    log_disp = np.log10(dispersion + eps)

    # Fit a linear trend log_disp ~ a * log_mu + b on genes that have
    # non‑zero mean and dispersion
    valid = nonzero & (dispersion > eps)
    if valid.sum() < 2:               # fall back to variance‑based selection
        variances = var
        return np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    # Linear regression (simple least‑squares)
    a, b = np.polyfit(log_mu[valid], log_disp[valid], deg=1)

    # Expected dispersion under the trend
    expected = a * log_mu + b
    residual = log_disp - expected          # positive residual → more variable

    # Genes with no valid residual are set to −inf so they never get selected
    residual[~valid] = -np.inf

    # Choose the top‑n_hvg residuals
    hvgs = np.argpartition(-residual, n_hvg - 1)[:n_hvg]
    return hvgs


def _select_hvg_variance(X, n_hvg):
    """
    Simple variance‑based HVG selector (fallback when dispersion fails).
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


def _weighted_cumulative_diffuse(data, P, n_iter, weight_decay=0.6):
    """
    Weighted cumulative diffusion:
        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i,
    with w_i = weight_decay ** i.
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
    Compress tiny positives while leaving larger values unchanged.
    For 0 < x < thresh:  x → x²/(x+β).  Zeros stay zero.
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


def _gene_sum_rescale(predicted, original, min_scale=0.95, max_scale=1.05):
    """
    Rescale each gene (column) so that its total matches the original column total.
    The per‑gene scaling factors are clipped to ``[min_scale, max_scale]``.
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


def _global_rescale(predicted, target_total):
    """
    Scale the entire matrix so that its sum equals ``target_total``.
    """
    cur_total = predicted.sum()
    if cur_total == 0:
        return predicted
    scale = target_total / cur_total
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
    Construct a row‑stochastic diffusion operator with an *adaptive*
    Gaussian kernel (per‑cell bandwidth).

    Steps
    -----
    1. Restrict to HVGs and optionally reduce dimensionality with TruncatedSVD.
    2. k‑NN search (cosine or euclidean).
    3. Compute per‑cell σ = median distance to its neighbours.
    4. Edge weight = exp(− d² / (σ_i·σ_j)).
    5. Symmetrise and row‑normalise.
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
        n_neighbors=knn + 1,  # +1 to keep self‑edge (later removed)
        metric=distance_metric,
        n_jobs=n_jobs,
        algorithm="auto",
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # Remove self‑edges (distance = 0, index = query point)
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # ------------------------------------------------------------------
    # 3️⃣   Adaptive Gaussian kernel
    # ------------------------------------------------------------------
    sigma_i = np.median(distances, axis=1)               # (n_cells,)
    # Guard against pathological zero bandwidths
    global_median = np.median(sigma_i)
    sigma_i[sigma_i <= 0] = global_median + 1e-12

    # Broadcast σ_i*σ_j for each neighbour edge (i→j)
    sigma_i_exp = sigma_i[:, None]                      # (n_cells, 1)
    sigma_j_exp = sigma_i[indices]                      # (n_cells, knn)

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
    blend_alpha=0.90,
    beta_shrink=0.001,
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
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style pipeline that
    respects the *reverse‑normalisation* order required for the Poisson
    constraint while improving log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of neighbours for the cell‑cell graph. Default:
        ``max(30, int(0.015 * n_cells))`` (≈50 for a typical PBMC).

    t : int, optional
        Highest diffusion power to include. ``None`` → ``6`` (slightly
        deeper than the classic MAGIC default).

    n_pca : int, optional
        Number of PCA dimensions for neighbourhood embedding.
        ``None`` → ``min(100, n_hvg)``.

    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(2000, int(0.30 * n_genes))``.

    offset : float, default 0.5
        Constant added before the √ variance‑stabilising transform.

    weight_decay : float ∈ (0, 1], default 0.8
        Geometric decay factor for the weighted‑cumulative diffusion.

    cumulative : bool, default True
        Use weighted‑cumulative diffusion when ``True``; otherwise perform a
        plain diffusion of exactly ``t`` steps.

    lowrank_components : int or None, optional
        Number of singular vectors retained in the low‑rank post‑processing
        step. ``None`` → ``max(5, n_pca // 3)``.

    blend_alpha : float ∈ [0, 1], default 0.90
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).

    beta_shrink : float, default 0.001
        Strength of the conditional small‑value shrinkage. Set to ``0`` to
        disable.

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
    # 0️⃣  Basic checks, RNG, defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X, dtype=np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells == 0 or n_genes == 0:
        return np.empty_like(X_arr)

    # ---- sensible defaults for PBMC -------------------------------
    if knn is None:
        knn = max(30, int(0.015 * n_cells))          # ≈50 for 3000‑cell PBMC
    if t is None:
        t = 6
    if n_hvg is None:
        n_hvg = min(2000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(5, n_pca // 3)

    if verbose:
        print("[magic_denoise]  shape:", X_arr.shape)
        print("[magic_denoise]  hyper‑params:", {
            "knn": knn, "t": t, "n_pca": n_pca, "n_hvg": n_hvg,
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
            "adaptive_sigma": adaptive_sigma,
        })

    # --------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform (adds small offset)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)

    # --------------------------------------------------------------
    # 2️⃣  Row‑normalise the √‑data (rows now sum to 1)
    # --------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # --------------------------------------------------------------
    # 3️⃣  Highly‑variable gene selection (dispersion based)
    # --------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_arr, n_hvg)
    if hvgs.size == 0:
        # Fallback – should never happen but be defensive
        hvgs = _select_hvg_variance(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise]  HVGs selected:", hvgs.size)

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
        # Non‑adaptive kernel is not needed for the benchmark; raise clear error.
        raise NotImplementedError(
            "Non‑adaptive sigma not implemented. Set adaptive_sigma=True."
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
            print("[magic_denoise]  low‑rank SVD (k = {})".format(
                lowrank_components))
        diffused = _lowrank_approximation(
            diffused, lowrank_components, random_state=rnd
        )

    # --------------------------------------------------------------
    # 7️⃣  Blend diffused matrix with the raw normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise]  blending (α = {})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 8️⃣  Inverse √‑transform and restore original library scaling
    # --------------------------------------------------------------
    denoised = np.square(diffused)                     # back to “counts”
    denoised = denoised * libsize_sqrt[:, None]       # undo √‑library scaling

    # --------------------------------------------------------------
    # 9️⃣  Gene‑wise rescaling (optional, with tighter clipping)
    # --------------------------------------------------------------
    if rescale_genes:
        if verbose:
            print("[magic_denoise]  gene‑wise rescaling "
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
            print("[magic_denoise]  conditional shrinkage "
                  "(β = {}, thresh = {})".format(beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Global count‑sum normalisation (required for Poisson metric)
    # --------------------------------------------------------------
    target_total = X_arr.sum()
    denoised = _global_rescale(denoised, target_total)

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Safety – enforce non‑negativity and cast to ``float32``
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    denoised = denoised.astype(np.float32, copy=False)

    # --------------------------------------------------------------
    # 🎉  Return denoised matrix
    # --------------------------------------------------------------
    return denoised
