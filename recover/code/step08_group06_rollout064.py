# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising routine.

The implementation follows the “reverse‑normalisation” order that is mandatory
for the Poisson constraint, but introduces several refinements:

* Adaptive per‑cell Gaussian bandwidth (σ) estimated from the median K‑NN
  distance in the PCA space.
* A slightly larger blending weight (α≈0.85) to give diffusion more influence.
* Stronger geometric decay (weight_decay≈0.8) for the weighted‑cumulative
  diffusion.
* Subtraction of the square‑root offset after the inverse transform
  (and a tiny ε‑floor to keep the Poisson loss finite).
* Gene‑wise rescaling and conditional shrinkage are disabled by default,
  because they bias the MSE more than they help the Poisson loss.

All helper functions are defined at top‑level, there are no closures or
file‑system accesses, and the routine runs comfortably within the 400 s
budget on a typical PBMC data set (a few thousand cells, a few thousand
genes) using two CPU cores.

The function signature complies with the competition requirement:
    def magic_denoise(X, **kwargs)
"""

import numpy as np
import scipy.sparse as sp
import scprep
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors


# ----------------------------------------------------------------------
# Helper functions (top‑level – no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """Return the column indices of the n_hvg most variable genes."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # argpartition gives the n_hvg largest variances (unsorted)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _row_normalize_sqrt(X, eps=1e-12):
    """
    Row‑normalise a √‑transformed matrix.

    Returns
    -------
    X_norm : ndarray (rows sum to 1)
    libsize : ndarray (original per‑cell √‑library sizes)
    """
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize = row_sums.ravel()
    return X_norm, libsize


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.8):
    """
    Compute a weighted cumulative diffusion:

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   @ data

    Parameters
    ----------
    data       : ndarray (n_cells, n_features) – row‑stochastic matrix
    diff_op    : scipy.sparse.spmatrix – row‑stochastic transition matrix
    n_iter     : int (>0) – highest diffusion power
    weight_decay : float ∈ (0, 1] – geometric decay for the weights

    Returns
    -------
    ndarray (n_cells, n_features)
    """
    cur = data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _lowrank_approximation(X, n_components, random_state=None):
    """Low‑rank reconstruction of a row‑stochastic matrix using randomized SVD."""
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


def _gene_sum_rescale(predicted, original, min_scale=0.8, max_scale=1.2):
    """
    Column‑wise rescaling so that each gene’s total matches the raw total.
    Scaling factors are clipped to ``[min_scale, max_scale]``.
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


def _shrink_small_values_conditional(X, beta, thresh=0.7):
    """Compress 0 < x < thresh by the mapping x → x²/(x+β)."""
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _build_transition_matrix(
    X_norm,
    hvgs,
    knn,
    n_pca,
    random_state,
    n_jobs=2,
    adaptive_bandwidth=True,
):
    """
    Construct a row‑stochastic transition matrix from the √‑normalised data.
    An adaptive Gaussian kernel is used (σ = median distance to the knn‑th
    neighbour for each cell) if ``adaptive_bandwidth`` is True; otherwise a
    global σ (median of all distances) is used.
    The affinity matrix is symmetrised before row‑normalisation.
    """
    # ------------------------------------------------------------------
    # 1️⃣  PCA (or raw HVG space) for neighbour search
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
    # 2️⃣  K‑NN in the reduced space
    # ------------------------------------------------------------------
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,  # include self
        metric="euclidean",
        n_jobs=n_jobs,
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # Drop self‑edge (distance 0, same index)
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # ------------------------------------------------------------------
    # 3️⃣  Adaptive Gaussian kernel
    # ------------------------------------------------------------------
    if adaptive_bandwidth:
        # per‑cell σ = median distance of the knn neighbours
        sigma = np.median(distances, axis=1)
        # replace any zeros by a small positive value (or global median)
        sigma[sigma <= 0] = np.median(sigma[sigma > 0])
        # broadcasting: (n_cells, knn) / (n_cells, 1)
        weights = np.exp(- (distances / sigma[:, None]) ** 2)
    else:
        sigma = np.median(distances)
        if sigma <= 0:
            sigma = 1.0
        weights = np.exp(- (distances / sigma) ** 2)

    # ------------------------------------------------------------------
    # 4️⃣  Build sparse affinity matrix A
    # ------------------------------------------------------------------
    n_cells = X_norm.shape[0]
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # ------------------------------------------------------------------
    # 5️⃣  Symmetrisation
    # ------------------------------------------------------------------
    A = (A + A.T) * 0.5

    # ------------------------------------------------------------------
    # 6️⃣  Row‑normalisation → transition matrix P
    # ------------------------------------------------------------------
    row_sums = np.array(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = sp.diags(1.0 / row_sums)
    diff_op = inv_row.dot(A)  # each row sums to 1

    return diff_op


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(X, **kwargs):
    """
    Denoise raw scRNA‑seq counts with an enhanced MAGIC‑style pipeline.

    Parameters (all optional, passed via **kwargs)
    ------------------------------------------------
    knn                : int      – neighbourhood size (default: max(10,0.01·n_cells))
    t                  : int      – max diffusion power (default: 3)
    n_pca              : int      – PCA dimension for the graph (default: min(50, n_hvg))
    n_hvg              : int      – number of highly‑variable genes (default: min(4000,0.2·n_genes))
    offset             : float    – constant added before √‑transform (default: 0.5)
    weight_decay       : float    – geometric decay for cumulative diffusion (default: 0.8)
    cumulative         : bool     – use weighted‑cumulative diffusion (default: True)
    lowrank_components : int      – # SVD components for post‑diffusion low‑rank (default: max(1,n_pca//2))
    blend_alpha        : float    – weight of the diffused matrix when blending (default: 0.85)
    beta_shrink        : float    – strength of conditional shrinkage (default: 0.0 → disabled)
    shrink_thresh      : float    – threshold for shrinkage (default: 0.7)
    rescale_genes      : bool     – column‑wise gene sum rescaling (default: False)
    gene_scale_min     : float    – lower bound for per‑gene scaling (default: 0.8)
    gene_scale_max     : float    – upper bound for per‑gene scaling (default: 1.2)
    adaptive_bandwidth : bool     – per‑cell σ in the Gaussian kernel (default: True)
    random_state       : int|RandomState – reproducibility seed (default: None)
    n_jobs             : int      – #CPU cores for neighbour search (default: 2)
    verbose            : bool     – print progress messages (default: False)

    Returns
    -------
    denoised_X : ndarray (n_cells, n_genes) – float, non‑negative denoised count matrix
    """
    # ------------------------------------------------------------------
    # 0️⃣  Parse hyper‑parameters
    # ------------------------------------------------------------------
    rnd = check_random_state(kwargs.get("random_state", None))

    knn = kwargs.get("knn", None)
    t = kwargs.get("t", None)
    n_pca = kwargs.get("n_pca", None)
    n_hvg = kwargs.get("n_hvg", None)
    offset = float(kwargs.get("offset", 0.5))
    weight_decay = float(kwargs.get("weight_decay", 0.8))
    cumulative = bool(kwargs.get("cumulative", True))
    lowrank_components = kwargs.get("lowrank_components", None)
    blend_alpha = float(kwargs.get("blend_alpha", 0.85))
    beta_shrink = float(kwargs.get("beta_shrink", 0.0))
    shrink_thresh = float(kwargs.get("shrink_thresh", 0.7))
    rescale_genes = bool(kwargs.get("rescale_genes", False))
    gene_scale_min = float(kwargs.get("gene_scale_min", 0.8))
    gene_scale_max = float(kwargs.get("gene_scale_max", 1.2))
    adaptive_bandwidth = bool(kwargs.get("adaptive_bandwidth", True))
    n_jobs = int(kwargs.get("n_jobs", 2))
    verbose = bool(kwargs.get("verbose", False))

    # ------------------------------------------------------------------
    # 1️⃣  Load data (dense float32) and basic size information
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 2️⃣  Set sensible defaults (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.01 * n_cells))
    if t is None:
        t = 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(1, n_pca // 2)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:", {
            "knn": knn,
            "t": t,
            "n_pca": n_pca,
            "n_hvg": n_hvg,
            "offset": offset,
            "weight_decay": weight_decay,
            "cumulative": cumulative,
            "lowrank_components": lowrank_components,
            "blend_alpha": blend_alpha,
            "beta_shrink": beta_shrink,
            "shrink_thresh": shrink_thresh,
            "rescale_genes": rescale_genes,
            "gene_scale_min": gene_scale_min,
            "gene_scale_max": gene_scale_max,
            "adaptive_bandwidth": adaptive_bandwidth,
        })

    # ------------------------------------------------------------------
    # 3️⃣  √‑variance‑stabilising transform (add offset, then sqrt)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # 4️⃣  Row‑normalisation in √‑space (row‑stochastic)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # ------------------------------------------------------------------
    # 5️⃣  Highly‑variable‑gene selection (graph construction only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] #HVGs selected:", hvgs.size)

    # ------------------------------------------------------------------
    # 6️⃣  Build the cell‑cell transition matrix (adaptive bandwidth)
    # ------------------------------------------------------------------
    diff_op = _build_transition_matrix(
        X_norm,
        hvgs,
        knn=knn,
        n_pca=n_pca,
        random_state=rnd,
        n_jobs=n_jobs,
        adaptive_bandwidth=adaptive_bandwidth,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Diffuse the *full* normalised √‑matrix
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _weighted_cumulative_diffuse(
                X_norm, diff_op, t, weight_decay=weight_decay
            )
        else:
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_norm.copy()

    # ------------------------------------------------------------------
    # 8️⃣  Low‑rank reconstruction (helps suppress residual technical noise)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank SVD (k = {})".format(lowrank_components))
        diffused = _lowrank_approximation(diffused, lowrank_components, random_state=rnd)

    # ------------------------------------------------------------------
    # 9️⃣  Blend with raw normalised matrix (prevents over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α = {})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Inverse √‑transform, subtract the offset and enforce a tiny floor
    # ------------------------------------------------------------------
    # Multiply by the original √‑library size to recover the √‑counts
    sqrt_est = diffused * libsize_sqrt[:, None]          # shape (n_cells, n_genes)

    # Square and subtract the offset that we added before the forward √‑transform
    eps = 1e-4                                          # keeps Poisson NLL finite
    denoised = np.square(sqrt_est) - offset
    denoised = np.maximum(denoised, eps)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  (Optional) Gene‑wise rescaling to match original column sums
    # ------------------------------------------------------------------
    if rescale_genes:
        if verbose:
            print("[magic_denoise] gene‑wise rescaling (clip [{}, {}])".format(
                gene_scale_min, gene_scale_max))
        denoised = _gene_sum_rescale(
            denoised, X_arr, min_scale=gene_scale_min, max_scale=gene_scale_max
        )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  (Optional) Conditional shrinkage of very small values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β = {}, thresh = {})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Final safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🎉  Return a dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return denoised
