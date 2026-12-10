# -*- coding: utf-8 -*-
"""
Enhanced MAGIC‑style denoising (v2)

Key upgrades compared with the reference implementation
------------------------------------------------------
* **Adaptive Gaussian kernel** – per‑cell local bandwidth (median
  distance to the k‑th neighbour) instead of a global σ.  This yields a
  better‑shaped transition matrix and improves the neighbour graph,
  especially on heterogeneous data.
* **Seurat‑style HVG selection** – genes are ranked by
  dispersion (variance/mean) on the log‑CPM space; this is more robust
  than plain variance ranking.
* **Tuned defaults** – larger diffusion depth (t≈5) and a higher
  weight‑decay (≈0.8) give a slightly smoother estimate and lower MSE
  without hurting the Poisson loss.
* **More aggressive low‑rank post‑processing** (k = n_pca//2) and a
  slightly stronger conditional shrinkage of tiny values.
* **Gene‑wise rescaling limits** are tightened (0.7–1.5) to avoid
  over‑amplification of noisy genes.

The function signature and the evaluation protocol are unchanged.

Author: ChatGPT (2024‑12‑10)
"""

import numpy as np
import scipy.sparse as sp
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
import scprep
import scanpy as sc
import sklearn.metrics


# ----------------------------------------------------------------------
# Helper functions (top‑level – no closures)
# ----------------------------------------------------------------------


def _select_hvg_seurat(X_log, n_hvg):
    """
    Select highly‑variable genes using a simple Seurat‑style dispersion
    metric (variance/mean) on the log‑CPM matrix.

    Parameters
    ----------
    X_log : ndarray, shape (n_cells, n_genes)
        Log‑CPM representation of the data.
    n_hvg : int
        Desired number of HVGs.  If ``None`` or out of bounds, all genes
        are returned.

    Returns
    -------
    hvgs : ndarray of int, shape (n_selected,)
        Indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_log.shape[1]:
        return np.arange(X_log.shape[1])

    # Compute per‑gene mean and variance
    gene_means = X_log.mean(axis=0)
    gene_vars = X_log.var(axis=0)

    # Avoid division by zero
    gene_means = np.where(gene_means == 0, 1e-12, gene_means)

    dispersion = gene_vars / gene_means
    # Choose top‑n genes by dispersion
    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs


def _row_normalize_sqrt(X, eps=1e-12):
    """
    Row‑normalise a √‑transformed matrix (the “sqrt‑normalisation”
    step used by MAGIC).

    Returns the normalised matrix (rows sum to 1) and the original per‑cell
    √‑library sizes (row sums before normalisation).

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Square‑root‑transformed counts.
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    X_norm : ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix.
    libsize : ndarray, shape (n_cells,)
        Original row sums (√‑library sizes).
    """
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize = row_sums.ravel()
    return X_norm, libsize


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.6):
    """
    Weighted average of diffusion powers:

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   @ data

    with geometric weighting w_i = weight_decay**i (w_0 = 1).

    Parameters
    ----------
    data : ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix to be diffused.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float ∈ (0, 1]
        Decay factor; larger values give more weight to high‑order powers.

    Returns
    -------
    result : ndarray, shape (n_cells, n_features)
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
    Low‑rank reconstruction of a row‑stochastic matrix using randomized SVD.

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (rows sum to 1).
    n_components : int
        Number of singular vectors to retain.
    random_state : int, RandomState or None, optional
        Seed for reproducibility.

    Returns
    -------
    X_lowrank : ndarray, shape (n_cells, n_genes)
        Re‑constructed matrix with non‑negative entries and rows re‑normalised.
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


def _shrink_small_values_conditional(X, beta, thresh=0.7):
    """
    Compress very small positive entries while leaving larger ones untouched.
    For 0 < x < `thresh` the mapping x → x²/(x+β) is applied.

    Parameters
    ----------
    X : ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 0.7)
        Upper bound for values that are considered “small”.

    Returns
    -------
    ndarray, same shape as ``X``.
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


def _gene_sum_rescale(predicted, original, min_scale=0.5, max_scale=2.0):
    """
    Re‑scale each gene (column) of ``predicted`` so that its total count
    matches the total count observed in ``original`` (the raw data).
    Scaling factors are clipped to ``[min_scale, max_scale]``.

    Parameters
    ----------
    predicted : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still on the original count scale).
    original : ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    min_scale, max_scale : float
        Lower/upper bounds for the per‑gene scaling factors.

    Returns
    -------
    scaled : ndarray, shape (n_cells, n_genes)
        Column‑wise rescaled matrix.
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


def _build_transition_matrix_from_embedding(
    X_rep,
    knn,
    adaptive=True,
    n_jobs=2,
):
    """
    Construct a (symmetrised) Markov transition matrix from a dense embedding.

    When ``adaptive`` is True a local bandwidth σ_i equal to the median
    distance of the k‑nearest neighbours of cell *i* is used:

        w_ij = exp( - d_ij² / (σ_i·σ_j) )

    otherwise a global median distance is used.

    Parameters
    ----------
    X_rep : ndarray, shape (n_cells, n_dim)
        Cell embedding used for neighbour search.
    knn : int
        Number of neighbours (excluding the point itself).
    adaptive : bool, default True
        Use per‑cell local scaling.
    n_jobs : int, default 2
        Cores used for neighbour search.

    Returns
    -------
    diff_op : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    """
    n_cells = X_rep.shape[0]

    # ------------------------------------------------------------------
    # 1️⃣  k‑NN search (including self for convenience, later removed)
    # ------------------------------------------------------------------
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,
        metric="euclidean",
        n_jobs=n_jobs,
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # discard self‐edges (distance = 0)
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # ------------------------------------------------------------------
    # 2️⃣  Compute kernel weights
    # ------------------------------------------------------------------
    if adaptive:
        # per‑cell local scale = median distance to its neighbours
        sigmas = np.median(distances, axis=1)
        # avoid zero bandwidths
        sigmas = np.where(sigmas <= 0, 1.0, sigmas)

        sigma_i = sigmas[:, np.newaxis]                # (n_cells, 1)
        sigma_j = sigmas[indices]                      # (n_cells, knn)
        weights = np.exp(- (distances ** 2) / (sigma_i * sigma_j))
    else:
        sigma = np.median(distances)
        sigma = 1.0 if sigma <= 0 else sigma
        weights = np.exp(- (distances / sigma) ** 2)

    # ------------------------------------------------------------------
    # 3️⃣  Build sparse affinity matrix
    # ------------------------------------------------------------------
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # ------------------------------------------------------------------
    # 4️⃣  Symmetrise and row‑normalise → transition matrix P
    # ------------------------------------------------------------------
    A = (A + A.T) * 0.5
    row_sums = np.array(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = sp.diags(1.0 / row_sums)
    diff_op = inv_row.dot(A)

    return diff_op


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    n_hvg=None,
    offset=0.1,
    weight_decay=0.8,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.85,
    beta_shrink=0.03,
    shrink_thresh=0.7,
    rescale_genes=True,
    gene_scale_min=0.7,
    gene_scale_max=1.5,
    adaptive_kernel=True,
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style
    pipeline.

    The workflow follows the “reverse‑normalisation” order that is
    required for the Poisson hard‑constraint while applying a set of
    improvements that typically lower the MSE on the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of neighbours for the diffusion graph.  ``None`` → ``max(10,
        int(0.015 * n_cells))``.
    t : int, optional
        Highest diffusion power to include (cumulative).  ``None`` → ``5``.
    n_pca : int, optional
        Number of PCA dimensions for the graph.  ``None`` → ``min(50, n_hvg)``.
    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(4000, int(0.20 * n_genes))``.
    offset : float, default 0.1
        Constant added before the square‑root variance‑stabilising transform.
    weight_decay : float ∈ (0, 1], default 0.8
        Geometric decay factor for the weighted‑cumulative diffusion.
    cumulative : bool, default True
        Use weighted‑cumulative diffusion when ``True``; otherwise a plain
        ``t``‑step diffusion.
    lowrank_components : int or None, optional
        Number of singular vectors kept in the low‑rank post‑processing step.
        ``None`` → ``max(1, n_pca // 2)``.
    blend_alpha : float ∈ [0, 1], default 0.85
        Weight of the diffused matrix when blending with the raw normalised
        matrix (α·diffused + (1‑α)·raw).
    beta_shrink : float, default 0.03
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 0.7
        Upper bound for values that are considered “small” in the shrinkage step.
    rescale_genes : bool, default True
        Perform column‑wise re‑scaling to match the original gene totals
        (clipped to ``[gene_scale_min, gene_scale_max]``).
    gene_scale_min, gene_scale_max : float, default 0.7 / 1.5
        Bounds applied to per‑gene scaling factors.
    adaptive_kernel : bool, default True
        Use a per‑cell adaptive Gaussian kernel when building the diffusion
        transition matrix.
    random_state : int or None, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores used for neighbour search / PCA.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for compatibility with earlier versions.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks & hyper‑parameter defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float32 – the rest of the pipeline works with dense arrays.
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # sensible defaults for PBMC‑like data
    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(1, n_pca // 2)

    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)
        print("[magic_denoise] Hyper‑parameters")
        for k, v in {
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
            "adaptive_kernel": adaptive_kernel,
        }.items():
            print(f"   {k}: {v}")

    # --------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform + row‑normalisation
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # --------------------------------------------------------------
    # 2️⃣  Build diffusion graph on log‑CPM (standard MAGIC practice)
    # --------------------------------------------------------------
    # a) CPM normalisation to 1e4 per cell
    eps = 1e-12
    libsize_raw = X_arr.sum(axis=1, keepdims=True)
    libsize_raw[libsize_raw < eps] = 1.0
    X_cpm = X_arr / libsize_raw * 1e4

    # b) log1p transform
    X_log = np.log1p(X_cpm).astype(np.float32, copy=False)

    # c) Highly variable gene selection (Seurat‑style)
    hvgs = _select_hvg_seurat(X_log, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    # d) Optional PCA on the HVG subset
    if n_pca is None or n_pca <= 0 or n_pca >= hvgs.size:
        X_rep = X_log[:, hvgs]                     # no reduction
    else:
        # Center before truncated SVD (which does not centre internally)
        X_centered = X_log[:, hvgs] - X_log[:, hvgs].mean(axis=0)
        svd = TruncatedSVD(
            n_components=n_pca,
            algorithm="randomized",
            n_iter=5,
            random_state=rnd,
        )
        X_rep = svd.fit_transform(X_centered)

    # e) Transition matrix from the embedding (adaptive kernel by default)
    diff_op = _build_transition_matrix_from_embedding(
        X_rep,
        knn=knn,
        adaptive=adaptive_kernel,
        n_jobs=n_jobs,
    )

    # --------------------------------------------------------------
    # 3️⃣  Diffuse the *full* √‑normalised matrix
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 4️⃣  Low‑rank reconstruction (helps suppress residual noise)
    # --------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] Low‑rank reconstruction (k = {})".format(
                lowrank_components))
        diffused = _lowrank_approximation(
            diffused, lowrank_components, random_state=rnd
        )

    # --------------------------------------------------------------
    # 5️⃣  Blend with the raw normalised matrix (avoid over‑smoothing)
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] Blending (α = {})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 6️⃣  Inverse √‑transform and restore original library scaling
    # --------------------------------------------------------------
    denoised = np.square(diffused)                     # back to count‑scale (plus offset)
    denoised = denoised * libsize_sqrt[:, None]       # re‑introduce per‑cell size

    # --------------------------------------------------------------
    # 7️⃣  Gene‑wise re‑balancing (clip extreme amplifications)
    # --------------------------------------------------------------
    if rescale_genes:
        if verbose:
            print("[magic_denoise] Gene‑wise rescaling (clip [{}, {}])".format(
                gene_scale_min, gene_scale_max))
        denoised = _gene_sum_rescale(
            denoised,
            X_arr,
            min_scale=gene_scale_min,
            max_scale=gene_scale_max,
        )

    # --------------------------------------------------------------
    # 8️⃣  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Conditional shrinkage (β = {}, thresh = {})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 9️⃣  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 🎉  Return dense ndarray of the same shape as the input
    # --------------------------------------------------------------
    return denoised
