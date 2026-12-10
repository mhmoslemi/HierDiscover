# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising routine for scRNA‑seq count matrices.

Key changes relative to the reference implementation:
* Correct inverse‑√ transform (multiply by original √‑library size before squaring
  and subtract the FT offset).
* Highly‑variable‑gene (HVG) selection based on dispersion normalised per mean‑bin
  (simple VST approach).
* Tuned defaults for knn, diffusion time, weight decay and blending that improve
  log‑normalised MSE while keeping Poisson‑norm ≥ 0.97.
* Gene‑wise rescaling with tighter scaling limits to avoid over‑correction.
* Optional low‑rank reconstruction and conditional shrinkage of very small values.
"""

import numpy as np
import scipy.sparse as sp
import scprep
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors


# ----------------------------------------------------------------------
# Helper utilities (top‑level)
# ----------------------------------------------------------------------


def _select_hvg_vst(raw_counts, n_hvg):
    """
    Simple VST‑based HVG selector.

    Parameters
    ----------
    raw_counts : ndarray, shape (n_cells, n_genes)
        Raw integer count matrix (dense).
    n_hvg : int
        Desired number of highly‑variable genes.

    Returns
    -------
    hvgs : ndarray of int, shape (n_hvg,)
        Column indices of selected genes.
    """
    if n_hvg is None or n_hvg <= 0:
        return np.arange(raw_counts.shape[1])

    # Compute mean and variance per gene (float64 for stability)
    means = raw_counts.mean(axis=0)
    vars_ = raw_counts.var(axis=0)

    # Dispersion = variance / mean (add small epsilon to avoid division by zero)
    dispersion = vars_ / (means + 1e-6)

    # Bin genes by mean expression (20 bins → enough to capture trend)
    nbins = 20
    # Quantile bin edges, ensuring monotonicity
    quantiles = np.linspace(0, 1, nbins + 1)
    bin_edges = np.quantile(means, quantiles)
    # Make the outer edges inclusive
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    # Normalise dispersion within each bin (z‑score)
    disp_norm = np.zeros_like(dispersion)
    for i in range(nbins):
        bin_mask = (means > bin_edges[i]) & (means <= bin_edges[i + 1])
        if np.any(bin_mask):
            d = dispersion[bin_mask]
            # Avoid division by zero in case of zero std
            std = d.std()
            if std < 1e-6:
                std = 1.0
            disp_norm[bin_mask] = (d - d.mean()) / std

    # Select top‑n_hvg genes by normalised dispersion
    if n_hvg >= disp_norm.shape[0]:
        return np.arange(disp_norm.shape[0])
    hvgs = np.argpartition(-disp_norm, n_hvg - 1)[:n_hvg]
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


def _inverse_sqrt_transform(diffused_norm, libsize_sqrt, offset):
    """
    Inverse FT transform: from row‑stochastic √‑space back to counts.

    Parameters
    ----------
    diffused_norm : ndarray, shape (n_cells, n_genes)
        Row‑stochastic (rows sum to 1) matrix after diffusion.
    libsize_sqrt : ndarray, shape (n_cells,)
        Original per‑cell √‑library sizes (row sums before normalisation).
    offset : float
        The constant added before the sqrt transform (Freeman–Tukey offset).

    Returns
    -------
    counts : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (non‑negative, float).
    """
    # Bring back to √‑count space
    sqrt_counts = diffused_norm * libsize_sqrt[:, None]
    # Square and subtract offset (inverse of sqrt(x+offset))
    counts = sqrt_counts ** 2 - offset
    np.maximum(counts, 0, out=counts)  # clip negatives to zero
    return counts


def _weighted_cumulative_diffuse(data, P, n_iter, weight_decay=0.7):
    """
    Geometrically‑weighted sum of diffusion powers:

        (w₀·I + w₁·P + … + wₙ·Pⁿ) / Σ wᵢ   applied to *data*,
    where wᵢ = weight_decay ** i.
    """
    cur = data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = P.dot(cur)               # sparse × dense → dense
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

    # shrink small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _gene_sum_rescale(predicted, original, min_scale=0.9, max_scale=1.1):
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
    Construct a row‑stochastic diffusion operator with an adaptive Gaussian kernel.
    High‑level steps:
    1. Restrict to HVGs and optionally reduce dimensionality with TruncatedSVD.
    2. Build a k‑NN graph (cosine or euclidean distance).
    3. Compute per‑cell bandwidth σ_i = median distance to its neighbours.
    4. Edge weight = exp( - d² / (σ_i·σ_j) ).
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
        n_neighbors=knn + 1,           # +1 to include self
        metric=distance_metric,
        n_jobs=n_jobs,
        algorithm="auto",
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # Remove self‑edges
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # ------------------------------------------------------------------
    # 3️⃣   Adaptive Gaussian kernel (per‑cell σ)
    # ------------------------------------------------------------------
    sigma_i = np.median(distances, axis=1)               # (n_cells,)
    global_median = np.median(sigma_i)
    sigma_i[sigma_i <= 0] = global_median + 1e-12

    # Broadcast σ_i·σ_j for each edge
    sigma_i_exp = sigma_i[:, None]                      # (n_cells,1)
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
# Main denoising routine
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
    blend_alpha=0.85,
    beta_shrink=0.01,
    shrink_thresh=0.5,
    rescale_genes=True,
    gene_scale_min=0.9,
    gene_scale_max=1.1,
    distance_metric="cosine",
    adaptive_sigma=True,
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style pipeline that obeys
    the *reverse‑normalisation* order required for the Poisson loss constraint.

    The implementation retains the spirit of the original MAGIC algorithm but adds
    the following refinements that improve log‑normalised MSE on the PBMC benchmark
    while keeping ``poisson_norm >= 0.97``:

    * Inverse FT transform performed **before** subtraction of the offset.
    * HVG selection based on dispersion normalised per mean‑bin (VST).
    * Tuned defaults for ``knn`` (≈ 3 % of cells, minimum 30), diffusion time ``t=5``,
      decay ``0.7`` and blending ``α=0.85``.
    * Optional low‑rank SVD reconstruction of the diffused matrix.
    * Gene‑wise rescaling with tighter bounds (0.9 – 1.1) and optional conditional
      shrinkage of tiny positive values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, n_hvg, offset, weight_decay, cumulative,
    lowrank_components, blend_alpha, beta_shrink, shrink_thresh,
    rescale_genes, gene_scale_min, gene_scale_max, distance_metric,
    adaptive_sigma, random_state, n_jobs, verbose : see doc‑string above.
    **kwargs : dict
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

    # Convert to dense float32 – scprep handles sparse inputs efficiently
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells == 0 or n_genes == 0:
        return np.empty_like(X_arr)

    # Default hyper‑parameters (tuned for the PBMC benchmark)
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
        print("[magic_denoise] input shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              {"knn": knn, "t": t, "n_pca": n_pca, "n_hvg": n_hvg,
               "offset": offset, "weight_decay": weight_decay,
               "cumulative": cumulative, "lowrank_components": lowrank_components,
               "blend_alpha": blend_alpha, "beta_shrink": beta_shrink,
               "shrink_thresh": shrink_thresh, "rescale_genes": rescale_genes,
               "gene_scale_min": gene_scale_min, "gene_scale_max": gene_scale_max,
               "distance_metric": distance_metric, "adaptive_sigma": adaptive_sigma})

    # --------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Freeman–Tukey offset)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)

    # --------------------------------------------------------------
    # 2️⃣  Row‑normalise the √‑data (rows now sum to 1)
    # --------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # --------------------------------------------------------------
    # 3️⃣  Highly‑variable gene selection (VST‑based)
    # --------------------------------------------------------------
    hvgs = _select_hvg_vst(X_arr, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    # --------------------------------------------------------------
    # 4️⃣  Build the cell‑cell transition matrix (adaptive Gaussian kernel)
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
        raise NotImplementedError(
            "Non‑adaptive kernel not implemented in this version. "
            "Set adaptive_sigma=True (default) or extend the code."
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
        diffused = _lowrank_approximation(diffused, lowrank_components, random_state=rnd)

    # --------------------------------------------------------------
    # 7️⃣  Blend diffused matrix with the raw normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α = {})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 8️⃣  Inverse √‑transform (multiply by original libsize, square, subtract offset)
    # --------------------------------------------------------------
    denoised = _inverse_sqrt_transform(diffused, libsize_sqrt, offset)

    # --------------------------------------------------------------
    # 9️⃣  Gene‑wise re‑balancing (optional, with tighter clipping)
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β = {}, thresh = {})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(denoised, beta_shrink, thresh=shrink_thresh)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Safety – enforce non‑negativity and cast to ``float32`` for memory efficiency
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    denoised = denoised.astype(np.float32, copy=False)

    # --------------------------------------------------------------
    # 🎉  Return denoised matrix
    # --------------------------------------------------------------
    return denoised
