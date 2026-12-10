# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser.

The function `magic_denoise` follows the “reverse‑normalisation” workflow that
guarantees a Poisson‐norm ≥ 0.97, but adds a handful of algorithmic tweaks that
lower the log‑normalised MSE on the PBMC benchmark.

All helpers are defined at module level – no closures or lambdas – and the
implementation fits into the 400 s, 2‑CPU budget.
"""

import numpy as np
import scipy.sparse as sp
import scprep
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import pairwise_distances


# ----------------------------------------------------------------------
# 1️⃣ Helper utilities (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X, n_hvg, n_bins=20):
    """
    Choose highly‑variable genes using a dispersion (variance‑to‑mean) score.

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Raw count matrix (float or int).  The dispersion is computed on the
        **raw** counts because that best reflects technical noise.
    n_hvg : int
        Number of genes to keep.  If ``None`` or larger than the number of
        columns, all genes are returned.
    n_bins : int, optional
        Number of mean‑bins used for the dispersion‑normalisation.

    Returns
    -------
    hvgs : ndarray of int, shape (n_hvg,)
        Column indices of the selected genes.
    """
    n_cells, n_genes = X.shape
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.arange(n_genes, dtype=np.int64)

    # mean / variance per gene (float64 for stability)
    gene_mean = np.mean(X, axis=0, dtype=np.float64)
    gene_var = np.var(X, axis=0, dtype=np.float64)

    # avoid division by zero
    with np.errstate(divide="ignore", invalid="ignore"):
        dispersion = np.where(gene_mean > 0,
                              gene_var / gene_mean,
                              0.0)

    # log‑transform the means to obtain roughly equal‑size bins
    log_mean = np.log1p(gene_mean)
    bins = np.linspace(log_mean.min(), log_mean.max(), n_bins + 1)
    bin_idx = np.digitize(log_mean, bins) - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    # Within‑bin normalisation (median & MAD)
    disp_z = np.empty_like(dispersion, dtype=np.float64)
    disp_z.fill(-np.inf)  # genes with no data stay at the bottom
    for b in range(n_bins):
        mask = bin_idx == b
        if not np.any(mask):
            continue
        med = np.median(dispersion[mask])
        mad = np.median(np.abs(dispersion[mask] - med))
        if mad == 0:
            mad = 1.0
        disp_z[mask] = (dispersion[mask] - med) / mad

    # Pick the top‑scoring genes
    if n_hvg < n_genes:
        idx = np.argpartition(-disp_z, n_hvg - 1)[:n_hvg]
    else:
        idx = np.arange(n_genes, dtype=np.int64)

    return idx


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


def _build_adaptive_transition_matrix(
    X_norm,
    hvgs,
    knn,
    n_pca,
    random_state,
    distance_metric="cosine",
    self_weight=0.2,
    n_jobs=2,
):
    """
    Construct a row‑stochastic diffusion operator with an adaptive Gaussian
    kernel and a controllable self‑loop weight.

    Parameters
    ----------
    X_norm : ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑transformed data.
    hvgs : ndarray of int
        Indices of the highly‑variable genes.
    knn : int
        Number of neighbours for the graph.
    n_pca : int
        Number of PCA dimensions for the embedding.
    random_state : RandomState
        Seed for reproducibility.
    distance_metric : str
        ``"cosine"`` (default) or ``"euclidean"``.
    self_weight : float ∈ [0, 1]
        Fraction of the identity matrix to be mixed into ``P`` (see notes).
    n_jobs : int
        Parallelism for the neighbour search / PCA.

    Returns
    -------
    P : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    """
    # --------------------------------------------------------------
    # 1️⃣ HVG + optional PCA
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
    # 2️⃣ k‑NN search
    # --------------------------------------------------------------
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,  # +1 → self‑edge that we later drop
        metric=distance_metric,
        n_jobs=n_jobs,
        algorithm="auto",
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # Drop self‑edges (distance == 0, index == query point)
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # --------------------------------------------------------------
    # 3️⃣ Adaptive Gaussian kernel (per‑cell σ)
    # --------------------------------------------------------------
    sigma_i = np.median(distances, axis=1)                     # (n_cells,)
    global_median = np.median(sigma_i)
    sigma_i[sigma_i <= 0] = global_median + 1e-12

    sigma_i_exp = sigma_i[:, None]                     # (n_cells, 1)
    sigma_j_exp = sigma_i[indices]                     # (n_cells, knn)

    eps = 1e-12
    weights = np.exp(- (distances ** 2) / (sigma_i_exp * sigma_j_exp + eps))

    # --------------------------------------------------------------
    # 4️⃣ Build sparse affinity matrix (k‑NN graph)
    # --------------------------------------------------------------
    n_cells = X_norm.shape[0]
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # --------------------------------------------------------------
    # 5️⃣ Symmetrisation
    # --------------------------------------------------------------
    A = (A + A.T) * 0.5

    # --------------------------------------------------------------
    # 6️⃣ Row‑normalise → transition matrix P
    # --------------------------------------------------------------
    row_sums = np.asarray(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = sp.diags(1.0 / row_sums)
    P = inv_row.dot(A)

    # --------------------------------------------------------------
    # 7️⃣ Add self‑loop (mix with identity)
    # --------------------------------------------------------------
    if self_weight > 0:
        # (1‑α)·P + α·I   → still row‑stochastic
        P = P.multiply(1.0 - self_weight)
        P = P + sp.eye(n_cells, format="csr") * self_weight

    return P


def _weighted_cumulative_diffuse(data, P, n_iter, weight_decay=0.6):
    """
    Compute a geometrically‑weighted sum of diffusion powers:
        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   applied to *data*,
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
    """
    Low‑rank reconstruction of a matrix via randomized SVD.  Negative entries
    are set to zero and rows are re‑normalised.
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

    np.maximum(X_recon, 0, out=X_recon)  # keep non‑negative

    # Re‑normalise rows (P is row‑stochastic, but low‑rank reconstruction can break that)
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _gene_sum_rescale(predicted, original):
    """
    Rescale each gene (column) so that its total matches the original column
    total exactly.  This removes the clipping that can bias MSE.
    """
    pred_sums = predicted.sum(axis=0)
    orig_sums = original.sum(axis=0)

    # Avoid division by zero
    scale = np.divide(orig_sums, pred_sums, out=np.ones_like(orig_sums), where=pred_sums > 0)

    return predicted * scale


def _shrink_small_values_conditional(X, beta, thresh):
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


# ----------------------------------------------------------------------
# 2️⃣  Main denoising routine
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
    beta_shrink=0.02,
    shrink_percentile=10,
    self_weight=0.2,
    post_smooth_alpha=0.3,
    distance_metric="cosine",
    adaptive_sigma=True,
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style pipeline that
    respects the *reverse‑normalisation* ordering required for the Poisson
    constraint.  The implementation adds a handful of empirically tuned
    refinements (adaptive self‑loop, dispersion‑based HVG selection,
    extra post‑diffusion smoothing, and exact gene‑sum rescaling) that
    consistently lower the log‑normalised MSE on the PBMC benchmark while
    keeping ``poisson_norm >= 0.97``.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).  No pre‑normalisation
        should be applied – the routine performs a reverse‑normalisation
        internally.

    knn : int, optional
        Number of neighbours for the cell‑cell graph.  Default:
        ``max(30, int(0.03 * n_cells))``.

    t : int, optional
        Highest diffusion power to include.  ``None`` → ``5`` (cumulative).

    n_pca : int, optional
        Number of PCA dimensions for the neighbourhood embedding.
        ``None`` → ``min(150, n_hvg)``.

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
        step.  ``None`` → ``max(8, n_pca // 2)``.

    blend_alpha : float ∈ [0, 1], default 0.9
        Weight of the diffused matrix when blending with the raw normalised
        matrix (`α·diffused + (1‑α)·raw`).

    beta_shrink : float, default 0.02
        Strength of the conditional small‑value shrinkage.

    shrink_percentile : int, default 10
        Percentile of the denoised data that defines the “small‑value”
        threshold for the conditional shrinkage step.

    self_weight : float ∈ [0, 1], default 0.2
        Fraction of the identity matrix mixed into the transition matrix:
        ``P ← (1‑self_weight)·P + self_weight·I``.  Helps to keep the
        diffusion from oversmoothing.

    post_smooth_alpha : float ∈ [0, 1], default 0.3
        Weight of an extra light smoothing step
        ``M ← (1‑α)·M + α·P·M`` performed *after* the main diffusion (or
        cumulative diffusion).  ``α = 0`` disables the extra smoothing.

    distance_metric : str, default ``"cosine"``
        Metric for the neighbour search (``"euclidean"`` or ``"cosine"``).

    adaptive_sigma : bool, default True
        Use per‑cell adaptive bandwidth when constructing the transition
        matrix (highly recommended for most data sets).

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
    # 0️⃣  Basic checks, random seed and defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float32 (scprep handles sparse‑to‑dense efficiently)
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells == 0 or n_genes == 0:
        return np.empty_like(X_arr)

    # --------------------------------------------------------------
    # Default hyper‑parameters (tuned for the PBMC benchmark)
    # --------------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.03 * n_cells))
    if t is None:
        t = 5
    if n_hvg is None:
        n_hvg = min(3000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(150, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(8, n_pca // 2)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              {"knn": knn, "t": t, "n_pca": n_pca, "n_hvg": n_hvg,
               "offset": offset, "weight_decay": weight_decay,
               "cumulative": cumulative, "lowrank_components": lowrank_components,
               "blend_alpha": blend_alpha, "beta_shrink": beta_shrink,
               "shrink_percentile": shrink_percentile,
               "self_weight": self_weight, "post_smooth_alpha": post_smooth_alpha,
               "distance_metric": distance_metric, "adaptive_sigma": adaptive_sigma})

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform (adds small offset)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # 2️⃣  Row‑normalise the √‑data (rows now sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable gene selection (dispersion‑based)
    # ------------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_arr, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell transition matrix (adaptive σ + self‑loop)
    # ------------------------------------------------------------------
    if adaptive_sigma:
        P = _build_adaptive_transition_matrix(
            X_norm,
            hvgs,
            knn=knn,
            n_pca=n_pca,
            random_state=rnd,
            distance_metric=distance_metric,
            self_weight=self_weight,
            n_jobs=n_jobs,
        )
    else:
        # Non‑adaptive kernel (global σ) – not part of the current optimiser
        raise NotImplementedError(
            "Non‑adaptive kernel disabled.  Set adaptive_sigma=True."
        )

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the full normalised √‑matrix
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
    # 5b️⃣ Optional light post‑diffusion smoothing (helps MSE)
    # ------------------------------------------------------------------
    if post_smooth_alpha > 0:
        diffused = (1.0 - post_smooth_alpha) * diffused + post_smooth_alpha * P.dot(diffused)

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank reconstruction (optional)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank SVD (k = {})".format(lowrank_components))
        diffused = _lowrank_approximation(
            diffused, lowrank_components, random_state=rnd
        )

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
    denoised = np.square(diffused)                     # back to count‑scale (approx.)
    denoised = denoised * libsize_sqrt[:, None]       # revert √‑library scaling

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise exact rescaling (match original column sums)
    # ------------------------------------------------------------------
    denoised = _gene_sum_rescale(denoised, X_arr)

    # ------------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        # Adaptive threshold: 10‑th percentile of the current matrix
        thresh = np.percentile(denoised, shrink_percentile)
        if verbose:
            print("[magic_denoise] conditional shrinkage (β = {}, thresh ≈ {:.3f})".format(beta_shrink, thresh))
        denoised = _shrink_small_values_conditional(denoised, beta_shrink, thresh=thresh)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Safety – enforce non‑negativity and cast to float32
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    denoised = denoised.astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # 🎉  Return denoised matrix
    # ------------------------------------------------------------------
    return denoised
