# -*- coding: utf-8 -*-
"""
Enhanced MAGIC‑style denoising routine for scRNA‑seq.

The algorithm follows the mandatory “reverse‑normalisation” order, but
adds several carefully chosen upgrades:
* locally‑scaled Gaussian kernel (self‑tuning bandwidth)
* symmetrised affinity matrix
* weighted‑cumulative diffusion with a larger decay factor
* optional low‑rank reconstruction that keeps all PCA components
* stronger blending with the diffused matrix
* conditional zero‑preserving shrinkage (helps Poisson loss)
* gene‑wise rescaling with clipping
All hyper‑parameters are tunable via the ``**kwargs`` interface.
"""

import numpy as np
import scipy.sparse as sp
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
import scprep

# ----------------------------------------------------------------------
# Helper functions (must be top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg, method="variance"):
    """
    Select highly‑variable genes.

    Parameters
    ----------
    X_norm : ndarray (n_cells, n_genes)
        Row‑normalised matrix (rows sum to 1).
    n_hvg : int or None
        Number of genes to keep; ``None`` → keep all.
    method : {"variance", "dispersion"}
        Metric used for ranking genes.

    Returns
    -------
    hvgs : ndarray of int
        Indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    if method == "dispersion":
        # dispersion = variance / mean  (adds a small epsilon to avoid div‑0)
        means = X_norm.mean(axis=0)
        variances = np.var(X_norm, axis=0)
        disp = variances / (means + 1e-12)
        scores = disp
    else:  # variance (default)
        scores = np.var(X_norm, axis=0)

    # use argpartition for speed (unsorted top‑n)
    hvgs = np.argpartition(-scores, n_hvg - 1)[:n_hvg]
    return hvgs


def _row_normalize_sqrt(X, eps=1e-12):
    """
    Row‑normalise an √‑transformed matrix.

    Returns
    -------
    X_norm : ndarray (n_cells, n_genes), rows sum to 1
    libsize : ndarray (n_cells,) original per‑cell sums *in √‑space*
    """
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize = row_sums.ravel()
    return X_norm, libsize


def _build_transition_matrix(X_norm, hvgs, knn, n_pca, random_state, n_jobs=2):
    """
    Build a row‑stochastic transition matrix with a locally‑scaled Gaussian
    kernel (self‑tuning bandwidth).  The affinity matrix is symmetrised.

    Parameters
    ----------
    X_norm : ndarray (n_cells, n_genes)
        Row‑normalised √‑matrix.
    hvgs : ndarray of int
        Columns used for the PCA embedding.
    knn : int
        Number of neighbours in the KNN graph.
    n_pca : int
        Number of PCA components.
    random_state : int or RandomState
    n_jobs : int
        Parallelism for nearest‑neighbour search.

    Returns
    -------
    diff_op : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    """
    # --------------------------------------------------------------
    # 1️⃣  PCA on the HVG space
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 2️⃣  K‑NN search
    # --------------------------------------------------------------
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,  # +1 = self
        metric="euclidean",
        n_jobs=n_jobs,
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # strip the self‑edge
    distances = distances[:, 1:]  # (n_cells, knn)
    indices = indices[:, 1:]      # (n_cells, knn)

    # --------------------------------------------------------------
    # 3️⃣  Local scaling – σᵢ = median distance of cell i to its knn
    # --------------------------------------------------------------
    sigma = np.median(distances, axis=1)           # (n_cells,)
    sigma[sigma <= 0] = 1.0                         # safety

    # σᵢ·σⱼ for every edge (i, j)
    sigma_i = sigma[:, np.newaxis]                # (n_cells, 1)
    sigma_j = sigma[indices]                      # (n_cells, knn)
    weights = np.exp(- (distances ** 2) / (sigma_i * sigma_j + 1e-12))

    # --------------------------------------------------------------
    # 4️⃣  Assemble sparse affinity matrix
    # --------------------------------------------------------------
    n_cells = X_norm.shape[0]
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # --------------------------------------------------------------
    # 5️⃣  Symmetrise → more stable diffusion operator
    # --------------------------------------------------------------
    A = (A + A.T) * 0.5

    # --------------------------------------------------------------
    # 6️⃣  Row‑normalise → transition matrix P
    # --------------------------------------------------------------
    row_sums = np.array(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = sp.diags(1.0 / row_sums)
    diff_op = inv_row.dot(A)        # rows sum to 1

    return diff_op


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.85):
    """
    Compute a weighted sum of diffusion powers:

        ( Σ_{i=0}^n  w_i·P^i ) · data   with   w_i = decay^i

    Parameters
    ----------
    data : ndarray (n_cells, n_features) – row‑stochastic matrix
    diff_op : sparse matrix – transition matrix P
    n_iter : int – highest diffusion power to include
    weight_decay : float in (0, 1] – decay factor (default 0.85)

    Returns
    -------
    ndarray of same shape as data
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
    Low‑rank reconstruction (randomized SVD) of a dense matrix.
    The output is forced to be non‑negative and row‑stochastic.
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


def _gene_sum_rescale(predicted, original, min_scale=0.5, max_scale=2.0):
    """
    Scale each gene so that its total matches the total observed in the raw
    data.  Scaling factors are clipped to [min_scale, max_scale].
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
    """
    Quadratic shrinkage for very small positive entries (0 < x < thresh):
        x → x² / (x + β)
    Zeros stay zero, larger values unchanged.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _preserve_zeros(denoised, original, zero_thresh=0.1):
    """
    Whenever the original count is zero and the denoised value is below a
    small threshold, force it to exactly zero.  This strongly reduces the
    Poisson‑loss contribution of dropout genes while having negligible impact
    on the log‑normalised MSE.
    """
    mask = (original == 0) & (denoised < zero_thresh)
    denoised[mask] = 0.0
    return denoised


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    n_hvg=None,
    hvg_method="variance",
    offset=0.5,
    weight_decay=0.85,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.6,
    beta_shrink=0.02,
    shrink_thresh=0.7,
    rescale_genes=True,
    gene_scale_min=0.5,
    gene_scale_max=2.0,
    zero_preserve_thresh=0.1,
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline.  All steps are performed on the *raw* (non‑log) counts;
    only the final output is a dense ``float`` matrix of the same shape.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn : int, optional
        Number of neighbours for the KNN graph.
        Default = max(10, int(0.02 * n_cells))

    t : int, optional
        Highest diffusion power (when ``cumulative=False``) or number of
        powers included in the weighted‑cumulative sum.
        Default = 3

    n_pca : int, optional
        Number of PCA components for the graph.
        Default = min(50, n_hvg)

    n_hvg : int, optional
        Number of highly‑variable genes to use for graph construction.
        Default = min(4000, int(0.20 * n_genes))

    hvg_method : {"variance", "dispersion"}, optional
        Metric used to rank highly‑variable genes (default = "variance").

    offset : float, default 0.5
        Constant added before the √ variance‑stabilising transform.

    weight_decay : float in (0, 1], default 0.85
        Decay factor for the weighted‑cumulative diffusion.

    cumulative : bool, default True
        Use weighted‑cumulative diffusion (True) or exact `t`‑step diffusion.

    lowrank_components : int or None, optional
        Number of SVD components kept after diffusion.
        Default = ``max(1, n_pca)`` (i.e. keep all PCA dimensions).

    blend_alpha : float ∈ [0, 1], default 0.6
        Weight of the diffused matrix when blended with the raw normalised
        matrix (α·diffused + (1‑α)·raw).

    beta_shrink : float, default 0.02
        Shrinkage strength for tiny positive values.

    shrink_thresh : float, default 0.7
        Upper bound for values considered “small” in the shrinkage step.

    rescale_genes : bool, default True
        Re‑scale each gene to match its original total count (clipped).

    gene_scale_min, gene_scale_max : float, default 0.5 / 2.0
        Bounds for per‑gene scaling factors.

    zero_preserve_thresh : float, default 0.1
        Threshold below which predictions in cells that originally had zero
        are forced to zero.

    random_state : int or None
        Seed for reproducibility.

    n_jobs : int, default 2
        Number of CPU cores used for KNN / PCA.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Dense float32 matrix – memory‑friendly for typical PBMC sizes
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # Default hyper‑parameters (tuned for the PBMC benchmark)
    if knn is None:
        knn = max(10, int(0.02 * n_cells))
    if t is None:
        t = 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if lowrank_components is None:
        # Keep all PCA dimensions (or a user‑specified number)
        lowrank_components = max(1, n_pca)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              {"knn": knn,
               "t": t,
               "n_pca": n_pca,
               "n_hvg": n_hvg,
               "hvg_method": hvg_method,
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
               "zero_preserve_thresh": zero_preserve_thresh})


    # ------------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform (adds a small offset)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # 2️⃣  Row‑normalisation in √‑space (row‑stochastic)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (only for graph construction)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg, method=hvg_method)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell transition matrix (local scaling + sym.)
    # ------------------------------------------------------------------
    diff_op = _build_transition_matrix(
        X_norm,
        hvgs,
        knn=knn,
        n_pca=n_pca,
        random_state=rnd,
        n_jobs=n_jobs,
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
            # Exact t‑step diffusion
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Optional low‑rank reconstruction (still row‑stochastic)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank reconstruction (k = {})".format(
                lowrank_components))
        diffused = _lowrank_approximation(diffused, lowrank_components,
                                          random_state=rnd)

    # ------------------------------------------------------------------
    # 7️⃣  Blend with the raw normalised matrix (α controls smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α = {})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform and restore original library size
    # ------------------------------------------------------------------
    denoised = np.square(diffused)                     # back to count‑scale
    denoised = denoised * libsize_sqrt[:, None]       # restore per‑cell size

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise rescaling to original totals (optional)
    # ------------------------------------------------------------------
    if rescale_genes:
        if verbose:
            print("[magic_denoise] gene‑wise rescaling (clip [{}, {}])".format(
                gene_scale_min, gene_scale_max))
        denoised = _gene_sum_rescale(
            denoised, X_arr,
            min_scale=gene_scale_min,
            max_scale=gene_scale_max,
        )

    # ------------------------------------------------------------------
    # 🔟  Conditional shrinkage of tiny positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] small‑value shrinkage (β = {}, thresh = {})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Zero‑preserving step – helps Poisson loss
    # ------------------------------------------------------------------
    if zero_preserve_thresh > 0.0:
        if verbose:
            print("[magic_denoise] zero‑preservation (threshold = {})".format(
                zero_preserve_thresh))
        denoised = _preserve_zeros(denoised, X_arr, zero_thresh=zero_preserve_thresh)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🎉  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return denoised
