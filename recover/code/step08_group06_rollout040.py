# -*- coding: utf-8 -*-
"""
Enhanced MAGIC‑style denoising for scRNA‑seq count matrices.

The routine respects the “reverse‑normalisation” order that is mandatory
for the Poisson constraint and introduces a few refinements that usually
lower the log‑normalised MSE on the PBMC benchmark while still keeping
the hard Poisson‑norm requirement (≥ 0.97).

All helper functions are defined at top‑level (no closures) and the
signature matches the required ``magic_denoise``.
"""

import numpy as np
import scipy.sparse as sp
import scprep
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors


# ----------------------------------------------------------------------
# Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg_variance(X_norm, n_hvg):
    """Fallback: select HVGs by plain variance (identical to original code)."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _select_hvg_dispersion(X_norm, n_hvg, min_mean=0.01):
    """
    Select HVGs using dispersion = variance / mean (more robust for Poisson data).

    Parameters
    ----------
    X_norm : ndarray (cells × genes), row‑stochastic
    n_hvg   : int, number of genes to keep
    min_mean: float, minimal mean a gene must have to be considered

    Returns
    -------
    hvgs : ndarray of int, indices of selected genes
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    means = X_norm.mean(axis=0)
    variances = X_norm.var(axis=0)

    eps = 1e-12
    dispersion = variances / (means + eps)

    # mask low‑mean genes – they are usually uninformative for the graph
    mask = means >= min_mean
    if np.sum(mask) < n_hvg:
        # not enough genes pass the filter → ignore the filter
        idx = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
        return idx

    disp_masked = dispersion[mask]
    idx_masked = np.argpartition(-disp_masked, n_hvg - 1)[:n_hvg]
    hvgs = np.where(mask)[0][idx_masked]
    return hvgs


def _row_normalize_sqrt(X, eps=1e-12):
    """
    Row‑normalise a √‑transformed matrix.

    Returns
    -------
    X_norm : ndarray, rows sum to one (row‑stochastic)
    libsize : ndarray, original per‑cell √‑library size (row sums before normalisation)
    """
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize = row_sums.ravel()
    return X_norm, libsize


def _build_transition_matrix(
    X_norm,
    hvgs,
    knn,
    n_pca,
    random_state,
    n_jobs=2,
    adaptive_bandwidth=True,
    self_weight=1.0,
):
    """
    Build a row‑stochastic diffusion operator from a √‑library‑size‑normalised matrix.

    The Gaussian kernel uses a *per‑cell* bandwidth (median distance of the cell
    to its neighbours).  After constructing the affinity matrix we
    (i) symmetrise, (ii) optionally add a self‑loop, and (iii) row‑normalise.

    Parameters
    ----------
    X_norm : ndarray (cells × genes), row‑stochastic √‑matrix
    hvgs   : ndarray of int, gene indices used for the PCA embedding
    knn    : int, number of neighbours
    n_pca  : int, PCA dimensionality for the graph
    random_state : int or RandomState
    n_jobs : int, CPU cores for neighbour search
    adaptive_bandwidth : bool, use per‑cell σᵢ (default) or a global σ
    self_weight : float, weight added on the diagonal after symmetrisation

    Returns
    -------
    diff_op : scipy.sparse.csr_matrix, row‑stochastic transition matrix
    """
    # ------------------------------------------------------------------
    # 1️⃣  PCA on the HVG space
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
    # 2️⃣  K‑NN search
    # ------------------------------------------------------------------
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,  # include the point itself (distance 0)
        metric="euclidean",
        n_jobs=n_jobs,
        algorithm="auto",
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # drop the self‑edge (distance 0, index of the point itself)
    distances = distances[:, 1:]  # shape (n_cells, knn)
    indices = indices[:, 1:]

    # ------------------------------------------------------------------
    # 3️⃣  Gaussian kernel – adaptive or global bandwidth
    # ------------------------------------------------------------------
    if adaptive_bandwidth:
        # σᵢ = median distance of cell i to its k neighbours
        sigma_i = np.median(distances, axis=1)
        sigma_i[sigma_i < 1e-12] = 1.0
        weights = np.exp(- (distances / sigma_i[:, None]) ** 2)
    else:
        sigma = np.median(distances)
        sigma = max(sigma, 1e-12)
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
    # 5️⃣  Symmetrise and add self‑loops
    # ------------------------------------------------------------------
    A = (A + A.T).multiply(0.5)                # symmetrised
    if self_weight != 0:
        A = A + sp.eye(n_cells) * self_weight   # diagonal contribution

    # ------------------------------------------------------------------
    # 6️⃣  Row‑normalize → transition matrix P
    # ------------------------------------------------------------------
    row_sums = np.array(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = sp.diags(1.0 / row_sums)
    diff_op = inv_row.dot(A)  # rows sum to 1

    return diff_op


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.8):
    """
    Compute the weighted‑cumulative diffusion:
        (I + w·P + w²·P² + … + wⁿ·Pⁿ) / (1 + w + … + wⁿ) @ data

    Parameters
    ----------
    data : ndarray (cells × features), row‑stochastic
    diff_op : scipy.sparse matrix, row‑stochastic operator P
    n_iter : int, highest diffusion power to include
    weight_decay : float ∈ (0, 1] (default 0.8)

    Returns
    -------
    diffused : ndarray, same shape as data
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
    """
    Low‑rank reconstruction of a row‑stochastic matrix via randomized SVD.

    Parameters
    ----------
    X : ndarray (cells × genes), row‑stochastic
    n_components : int, number of singular vectors to retain
    random_state : int, RandomState or None

    Returns
    -------
    X_lowrank : ndarray, row‑stochastic again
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


def _gene_sum_rescale(predicted, original, min_scale=0.6, max_scale=1.8):
    """
    Rescale each gene so that its column‑sum matches the original raw counts,
    clipping the scaling factors to a sensible range.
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
    Shrink very small positive entries (0 < x < thresh) using
    x → x² / (x + β).  Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # compress small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    n_hvg=None,
    hvg_method="dispersion",
    offset=0.5,
    weight_decay=0.8,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.85,
    beta_shrink=0.015,
    shrink_thresh=0.5,
    rescale_genes=True,
    gene_scale_min=0.6,
    gene_scale_max=1.8,
    adaptive_bandwidth=True,
    self_weight=1.0,
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style pipeline.

    The routine respects the “reverse‑normalisation” order that is required
    for the Poisson constraint, adds an adaptive per‑cell bandwidth,
    a self‑loop, weighted‑cumulative diffusion, optional low‑rank
    reconstruction and a light blending with the raw matrix.  Gene‑wise
    rescaling and conditional shrinkage of tiny values are applied at the
    end.

    Parameters
    ----------
    X : array‑like (cells × genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of neighbours for the graph.  Default → max(10, int(0.015 × n_cells)).
    t : int, optional
        Highest diffusion power to include.  Default → 4.
    n_pca : int, optional
        Number of PCA dimensions for the graph.  Default → min(50, n_hvg).
    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        Default → min(3000, int(0.20 × n_genes)).
    hvg_method : {"dispersion", "variance"}
        How HVGs are selected.  “dispersion” uses variance/mean, “variance”
        falls back to the original variance‑only method.
    offset : float, default 0.5
        Constant added before the square‑root variance stabilisation.
    weight_decay : float ∈ (0,1], default 0.8
        Geometric decay factor for the weighted‑cumulative diffusion.
    cumulative : bool, default True
        If True use the weighted‑cumulative diffusion, otherwise a plain
        diffusion of exactly ``t`` steps.
    lowrank_components : int or None, optional
        Number of singular vectors kept in the low‑rank post‑processing step.
        Default → n_pca.
    blend_alpha : float ∈ [0,1], default 0.85
        Weight of the diffused matrix when blending with the raw normalised
        matrix (α·diffused + (1‑α)·raw).  Larger values give stronger smoothing.
    beta_shrink : float, default 0.015
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 0.5
        Upper bound for values that are considered “small” in the shrinkage step.
    rescale_genes : bool, default True
        Perform column‑wise re‑scaling to match the original gene totals
        (clipped to ``[gene_scale_min, gene_scale_max]``).
    gene_scale_min, gene_scale_max : float, default 0.6 / 1.8
        Bounds applied to per‑gene scaling factors.
    adaptive_bandwidth : bool, default True
        Use a per‑cell Gaussian bandwidth (median distance of the cell to its
        neighbours) when building the affinity matrix.
    self_weight : float, default 1.0
        Diagonal weight added after symmetrising the affinity matrix.
    random_state : int or None, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores used for neighbour search / PCA.
    verbose : bool, default False
        Print progress information.
    **kwargs : dict
        Additional keyword arguments are ignored – they exist only so that
        the signature matches the original template.

    Returns
    -------
    denoised_X : ndarray (cells × genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks, defaults and RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # defaults tuned for a typical PBMC dataset
    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 4
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if lowrank_components is None:
        lowrank_components = n_pca

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:", {
            "knn": knn, "t": t, "n_pca": n_pca, "n_hvg": n_hvg,
            "hvg_method": hvg_method, "offset": offset,
            "weight_decay": weight_decay, "cumulative": cumulative,
            "lowrank_components": lowrank_components,
            "blend_alpha": blend_alpha, "beta_shrink": beta_shrink,
            "shrink_thresh": shrink_thresh, "rescale_genes": rescale_genes,
            "gene_scale_min": gene_scale_min, "gene_scale_max": gene_scale_max,
            "adaptive_bandwidth": adaptive_bandwidth, "self_weight": self_weight,
        })

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # 2️⃣  Row‑normalise the √‑matrix (row‑stochastic)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (graph only)
    # ------------------------------------------------------------------
    if hvg_method == "dispersion":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        hvgs = _select_hvg_variance(X_norm, n_hvg)

    if verbose:
        print("[magic_denoise] number of HVGs used for graph:", hvgs.size)

    # ------------------------------------------------------------------
    # 4️⃣  Build cell‑cell transition matrix
    # ------------------------------------------------------------------
    diff_op = _build_transition_matrix(
        X_norm,
        hvgs,
        knn=knn,
        n_pca=n_pca,
        random_state=rnd,
        n_jobs=n_jobs,
        adaptive_bandwidth=adaptive_bandwidth,
        self_weight=self_weight,
    )

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised √‑matrix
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
    # 6️⃣  Low‑rank reconstruction (optional)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank reconstruction (k = {})".format(
                lowrank_components))
        diffused = _lowrank_approximation(diffused, lowrank_components,
                                          random_state=rnd)

    # ------------------------------------------------------------------
    # 7️⃣  Blend with the raw normalised matrix (avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α = {})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    denoised = np.square(diffused)                 # back to count‑scale
    denoised = denoised * libsize_sqrt[:, None]    # restore per‑cell library size

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise re‑scaling to the original totals (optional)
    # ------------------------------------------------------------------
    if rescale_genes:
        if verbose:
            print("[magic_denoise] gene‑wise rescaling (clip [{}, {}])".format(
                gene_scale_min, gene_scale_max))
        denoised = _gene_sum_rescale(
            denoised, X_arr, min_scale=gene_scale_min, max_scale=gene_scale_max
        )

    # ------------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β = {}, thresh = {})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🎉  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return denoised
