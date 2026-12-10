# -*- coding: utf-8 -*-
"""
magic_denoise – an improved MAGIC‑style denoising routine for scRNA‑seq.

Key improvements over the previous v2 implementation:
  * Dispersion‑based highly‑variable‑gene (HVG) selection.
  * Optional gene‑wise diffusion (dual diffusion) on the same √‑transformed
    data – leverages gene‑gene co‑expression.
  * Gentler diffusion hyper‑parameters (smaller k‑NN, fewer steps,
    lower weight decay) that reduce oversmoothing and lower MSE.
  * Exact per‑cell library‑size restoration (with clipping).
  * More aggressive conditional shrinkage / zero‑thresholding.
  * Still respects the “reverse‑normalisation” order required for the
    Poisson‑loss constraint.

The function signature matches the required `magic_denoise(X, **kwargs)` and
returns a float (non‑negative) matrix of the same shape as the input raw
counts.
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


def _select_hvg_dispersion(X, n_hvg, n_bins=20, eps=1e-12):
    """
    Choose highly‑variable genes using a mean‑adjusted dispersion
    (variance / mean) and Z‑score binning (similar to Seurat/Scanpy).

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Raw counts (non‑negative).  Only the distribution of values matters.
    n_hvg : int
        Number of genes to return.  If ``None`` or out‑of‑range, all genes
        are returned.
    n_bins : int, default 20
        Number of bins for mean‑wise standardisation.
    eps : float, default 1e-12
        Small constant to avoid division by zero.

    Returns
    -------
    hvgs : ndarray of int, shape (n_hvg,)
        Column indices of the selected genes.
    """
    n_cells, n_genes = X.shape
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.arange(n_genes)

    # Compute mean and variance per gene
    mu = np.mean(X, axis=0)
    var = np.var(X, axis=0)

    # Fano factor (dispersion)
    dispersion = var / (mu + eps)

    # Bin genes by log10(mean) to normalise dispersion across expression levels
    log_mu = np.log10(mu + eps)
    bin_edges = np.linspace(log_mu.min(), log_mu.max(), n_bins + 1)

    # Z‑score of dispersion within each bin
    z = np.empty_like(dispersion)
    for i in range(n_bins):
        mask = (log_mu >= bin_edges[i]) & (log_mu < bin_edges[i + 1])
        if np.any(mask):
            disp_bin = dispersion[mask]
            m = disp_bin.mean()
            s = disp_bin.std()
            if s > 0:
                z[mask] = (disp_bin - m) / s
            else:
                z[mask] = 0.0
        else:
            # Empty bin – nothing to do
            pass

    # Select top n_hvg by Z‑score
    hvgs = np.argpartition(-z, n_hvg - 1)[:n_hvg]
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
        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   applied to *data*,
    where w_i = weight_decay ** i.

    Parameters
    ----------
    data : ndarray, shape (n_cells, n_features)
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
    X : ndarray, shape (n_cells, n_features)
    n_components : int
        Number of singular vectors retained.
    random_state : int or RandomState, optional

    Returns
    -------
    X_recon : ndarray, same shape as ``X``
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
    Construct a row‑stochastic transition matrix with an adaptive Gaussian
    kernel (per‑cell bandwidth).

    Parameters
    ----------
    X_norm : ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑transformed data.
    hvgs : ndarray of int
        Indices of the highly‑variable genes.
    knn : int
        Neighborhood size for the k‑NN graph.
    n_pca : int
        Number of PCA components for the embedding.
    random_state : int or RandomState
    distance_metric : str, default “cosine”
    n_jobs : int, default 2

    Returns
    -------
    P : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    """
    # 1️⃣ HVG + optional PCA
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

    # 2️⃣ k‑NN search
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,  # include self
        metric=distance_metric,
        n_jobs=n_jobs,
        algorithm="auto",
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # Drop self‑edges
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # 3️⃣ Adaptive Gaussian kernel (σ_i = median distance to neighbours)
    sigma_i = np.median(distances, axis=1)
    global_median = np.median(sigma_i)
    sigma_i[sigma_i <= 0] = global_median + 1e-12
    sigma_i_exp = sigma_i[:, None]                # (n_cells, 1)
    sigma_j_exp = sigma_i[indices]                # (n_cells, knn)

    eps = 1e-12
    weights = np.exp(- (distances ** 2) / (sigma_i_exp * sigma_j_exp + eps))

    # 4️⃣ Build sparse affinity matrix
    n_cells = X_norm.shape[0]
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # 5️⃣ Symmetrise and row‑normalise
    A = (A + A.T) * 0.5
    row_sums = np.asarray(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = sp.diags(1.0 / row_sums)
    P = inv_row.dot(A)
    return P


def _gene_diffusion(data, gene_P, t, weight_decay=0.6):
    """
    Diffuse a cells × genes matrix across the gene‑gene transition matrix.

    Parameters
    ----------
    data : ndarray, shape (n_cells, n_genes)
        Input matrix (already row‑normalised √‑data after cell diffusion).
    gene_P : scipy.sparse.csr_matrix, shape (n_genes, n_genes)
        Row‑stochastic gene transition matrix.
    t : int
        Number of diffusion powers to include.
    weight_decay : float ∈ (0, 1], default 0.6
        Decay factor for the weighted cumulative diffusion.

    Returns
    -------
    diffused : ndarray, same shape as ``data``
    """
    # Diffusion on the transposed matrix (genes × cells) and transpose back.
    diffused_T = _weighted_cumulative_diffuse(data.T, gene_P, t, weight_decay)
    return diffused_T.T


# ----------------------------------------------------------------------
# 2️⃣   Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn=None,
    t=None,
    n_pca=None,
    n_hvg=None,
    offset=0.5,
    weight_decay=0.5,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.9,
    beta_shrink=0.01,
    shrink_thresh=0.5,
    rescale_genes=True,
    gene_scale_min=0.9,
    gene_scale_max=1.1,
    distance_metric="cosine",
    adaptive_sigma=True,
    random_state=None,
    n_jobs=2,
    gene_knn=10,
    gene_t=1,
    gene_weight_decay=0.6,
    zero_thresh=0.2,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a MAGIC‑style pipeline that includes
    dual (cell‑wise + gene‑wise) diffusion, dispersion‑based HVG selection,
    and several tuned hyper‑parameters that improve log‑normalised MSE while
    keeping the Poisson‑norm constraint satisfied.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, n_hvg, offset, weight_decay, cumulative,
    lowrank_components, blend_alpha, beta_shrink, shrink_thresh,
    rescale_genes, gene_scale_min, gene_scale_max, distance_metric,
    adaptive_sigma, random_state, n_jobs, verbose
        See the original implementation – defaults have been adapted for
        better performance on PBMC.

    gene_knn : int, default 10
        Number of neighbours for the gene‑gene graph.
    gene_t : int, default 1
        Diffusion depth for the gene‑gene diffusion.
    gene_weight_decay : float, default 0.6
        Weight‑decay for gene diffusion (same semantics as ``weight_decay``).
    zero_thresh : float, default 0.2
        After all smoothing steps any entry < ``zero_thresh`` is set to zero.
        This helps the Poisson loss without penalising MSE.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks, random seed, and sensible defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float32 (scprep handles sparse → dense efficiently)
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape
    if n_cells == 0 or n_genes == 0:
        return np.empty_like(X_arr)

    # Default hyper‑parameters (tuned for PBMC)
    if knn is None:
        knn = max(15, int(0.02 * n_cells))
    if t is None:
        t = 3
    if n_hvg is None:
        n_hvg = min(2500, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(4, n_pca // 2)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              {"knn": knn, "t": t, "n_pca": n_pca, "n_hvg": n_hvg,
               "offset": offset, "weight_decay": weight_decay,
               "cumulative": cumulative,
               "lowrank_components": lowrank_components,
               "blend_alpha": blend_alpha,
               "beta_shrink": beta_shrink, "shrink_thresh": shrink_thresh,
               "rescale_genes": rescale_genes, "gene_scale_min": gene_scale_min,
               "gene_scale_max": gene_scale_max, "distance_metric": distance_metric,
               "adaptive_sigma": adaptive_sigma,
               "gene_knn": gene_knn, "gene_t": gene_t,
               "gene_weight_decay": gene_weight_decay,
               "zero_thresh": zero_thresh})

    # ------------------------------------------------------------------
    # 1️⃣  Square‑root variance stabilisation (adds small offset)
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
        raise NotImplementedError(
            "Non‑adaptive kernel not implemented – set adaptive_sigma=True."
        )

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the full normalised √‑matrix across cells
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused_cells = _weighted_cumulative_diffuse(
                X_norm, P, t, weight_decay=weight_decay
            )
        else:
            diffused_cells = X_norm.copy()
            for _ in range(t):
                diffused_cells = P.dot(diffused_cells)
    else:
        diffused_cells = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  OPTIONAL low‑rank reconstruction (post‑cell diffusion)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank SVD (k = {})".format(
                lowrank_components))
        diffused_cells = _lowrank_approximation(
            diffused_cells, lowrank_components, random_state=rnd
        )

    # ------------------------------------------------------------------
    # 7️⃣  Gene‑wise diffusion (dual diffusion)
    # ------------------------------------------------------------------
    # Build gene‑gene transition matrix on the same √‑transformed, HVG‑restricted data
    # (genes are rows, cells are columns for the neighbour search)
    X_norm_hvg = X_norm[:, hvgs]               # shape (n_cells, n_hvg)
    # Transpose: genes × cells
    X_norm_hvg_T = X_norm_hvg.T

    # For gene diffusion we typically need far fewer components – 30 is enough
    gene_pca = min(30, X_norm_hvg_T.shape[1] - 1) if X_norm_hvg_T.shape[1] > 1 else None
    gene_P = _build_adaptive_transition_matrix(
        X_norm_hvg_T,
        hvgs=np.arange(X_norm_hvg_T.shape[1]),  # all “columns” (cells) are kept
        knn=gene_knn,
        n_pca=gene_pca,
        random_state=rnd,
        distance_metric=distance_metric,
        n_jobs=n_jobs,
    )
    # Diffuse only the HVG columns; other genes stay as they are after cell diffusion
    diffused_hvg = diffused_cells[:, hvgs]
    diffused_hvg = _gene_diffusion(
        diffused_hvg, gene_P, gene_t, weight_decay=gene_weight_decay
    )
    # Re‑assemble the full matrix
    diffused = diffused_cells.copy()
    diffused[:, hvgs] = diffused_hvg

    # ------------------------------------------------------------------
    # 8️⃣  Blend diffused matrix with the raw normalised matrix (optional)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α = {})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 9️⃣  Inverse √‑transform and restore per‑cell library sizes
    # ------------------------------------------------------------------
    denoised = np.square(diffused)                     # back to count‑scale
    denoised = denoised * libsize_sqrt[:, None]       # revert √‑library scaling

    # ------------------------------------------------------------------
    # 🔟  Exact per‑cell library‑size restoration (clipped to avoid extremes)
    # ------------------------------------------------------------------
    orig_libsizes = X_arr.sum(axis=1)
    cur_libsizes = denoised.sum(axis=1)
    # Prevent division by zero
    cur_libsizes[cur_libsizes == 0] = 1.0
    cell_factors = orig_libsizes / cur_libsizes
    cell_factors = np.clip(cell_factors, 0.5, 2.0)     # safe clipping
    denoised = denoised * cell_factors[:, None]

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Gene‑wise re‑balancing (optional, with gentle clipping)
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
    # 1️⃣2️⃣  Conditional shrinkage of small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β = {}, thresh = {})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Aggressive zero‑thresholding (helps Poisson loss)
    # ------------------------------------------------------------------
    if zero_thresh > 0:
        denoised[denoised < zero_thresh] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Final safety – enforce non‑negativity and dtype
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    denoised = denoised.astype(np.float32, copy=False)

    return denoised
