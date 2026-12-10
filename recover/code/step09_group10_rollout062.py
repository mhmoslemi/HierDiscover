# -*- coding: utf-8 -*-
"""Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The algorithm works on log‑CPM values, builds an adaptive Gaussian kernel,
performs weighted‑cumulative diffusion, optional low‑rank reconstruction,
blends with the original matrix, rescales genes to their original totals
and finally applies a tiny conditional shrinkage of very small values.

All helper functions are defined at top level – no closures or lambdas –
and the code works with dense or sparse inputs.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
import scprep
import scanpy as sc
import warnings

# ----------------------------------------------------------------------
# Helper functions (top‑level – no closures)
# ----------------------------------------------------------------------


def _select_hvg(X: np.ndarray, n_hvg: int | None) -> np.ndarray:
    """Select the most variable genes (by variance) on a given matrix.

    Parameters
    ----------
    X : ndarray (n_cells, n_genes)
        Matrix on which variance is computed (e.g. log‑CPM).
    n_hvg : int or None
        Number of genes to keep. ``None`` or a value outside the valid range
        returns all genes.

    Returns
    -------
    hvgs : ndarray of int, shape (n_selected,)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X.shape[1]:
        return np.arange(X.shape[1])

    variances = np.var(X, axis=0)
    # ``np.argpartition`` gives the `n_hvg` largest variances (unsorted)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _log_cpm(X: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    """Convert raw counts to log1p‑CPM (log‑counts‑per‑ten‑thousand).

    Parameters
    ----------
    X : ndarray (n_cells, n_genes)
        Raw integer counts (dense or already converted to dense).
    target_sum : float, default 1e4
        Desired library size after normalisation (the usual “CPM” target).

    Returns
    -------
    log_cpm : ndarray, same shape as ``X`` (float32)
        Log‑transformed CPM values.
    """
    libsize = X.sum(axis=1, keepdims=True).astype(np.float32)
    eps = 1e-12
    libsize[libsize < eps] = 1.0
    cpm = X / libsize * target_sum
    return np.log1p(cpm).astype(np.float32, copy=False)


def _adaptive_transition_matrix(
    X_rep: np.ndarray,
    knn: int,
    n_jobs: int = 2,
) -> sp.csr_matrix:
    """Build a symmetrised, row‑stochastic transition matrix using a per‑cell
    adaptive Gaussian kernel.

    Parameters
    ----------
    X_rep : ndarray (n_cells, n_dim)
        Low‑dimensional embedding (e.g. PCA) used for neighbour search.
    knn : int
        Number of neighbours (excluding the point itself).
    n_jobs : int, default 2
        Parallelism for the neighbour search.

    Returns
    -------
    P : scipy.sparse.csr_matrix (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    """
    n_cells = X_rep.shape[0]

    # --------------------------------------------------------------
    # 1️⃣  K‑NN search (including the point itself)
    # --------------------------------------------------------------
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,
        metric="euclidean",
        n_jobs=n_jobs,
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # discard the self‑edge (distance = 0)
    distances = distances[:, 1:]   # shape (n_cells, knn)
    indices = indices[:, 1:]

    # --------------------------------------------------------------
    # 2️⃣  Adaptive bandwidth: σ_i = median distance of cell i to its neighbours
    # --------------------------------------------------------------
    sigma = np.median(distances, axis=1)   # shape (n_cells,)
    # fallback for degenerate rows
    global_median = np.median(distances)
    sigma[sigma <= 0] = global_median if global_median > 0 else 1.0

    # --------------------------------------------------------------
    # 3️⃣  Gaussian weights w_ij = exp( - (d_ij / σ_i)^2 )
    # --------------------------------------------------------------
    # broadcasting sigma (n_cells,1) over knn neighbours
    weights = np.exp(- (distances / sigma[:, None]) ** 2)

    # --------------------------------------------------------------
    # 4️⃣  Build sparse affinity matrix A
    # --------------------------------------------------------------
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # --------------------------------------------------------------
    # 5️⃣  Symmetrise & row‑normalise → transition matrix P
    # --------------------------------------------------------------
    A = (A + A.T) * 0.5          # make the graph undirected
    row_sums = np.array(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = sp.diags(1.0 / row_sums)
    P = inv_row.dot(A)           # P is row‑stochastic
    return P


def _weighted_cumulative_diffuse(
    data: np.ndarray,
    diff_op: sp.csr_matrix,
    n_iter: int,
    weight_decay: float = 0.6,
) -> np.ndarray:
    """Weighted average of diffusion powers:
        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   @ data
    where w_i = weight_decay**i (geometric weighting, w0 = 1).

    Parameters
    ----------
    data : ndarray (n_cells, n_features)
        Matrix to be diffused (rows correspond to cells).
    diff_op : scipy.sparse.csr_matrix (n_cells, n_cells)
        Row‑stochastic transition matrix.
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float ∈ (0, 1]
        Geometric decay factor; larger values give more weight to high‑order
        powers.

    Returns
    -------
    result : ndarray, same shape as ``data``.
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


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: int | np.random.RandomState | None = None,
) -> np.ndarray:
    """Low‑rank reconstruction of a matrix using randomized SVD.

    Parameters
    ----------
    X : ndarray (n_cells, n_genes)
        Matrix to be approximated.
    n_components : int
        Number of singular vectors to retain.
    random_state : int, RandomState or None, optional
        Seed for reproducibility.

    Returns
    -------
    X_lowrank : ndarray, same shape as ``X``.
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

    np.maximum(X_recon, 0, out=X_recon)  # enforce non‑negativity
    return X_recon


def _gene_sum_rescale(
    predicted: np.ndarray,
    original: np.ndarray,
    min_scale: float = 0.5,
    max_scale: float = 2.0,
) -> np.ndarray:
    """Match per‑gene column sums to the original counts (clipped scaling)."""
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


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 0.7,
) -> np.ndarray:
    """Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping  x → x²/(x+β)  is applied.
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
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int | None = None,
    t: int | None = None,
    n_pca: int | None = None,
    n_hvg: int | None = None,
    weight_decay: float = 0.7,
    cumulative: bool = True,
    lowrank_components: int | None = None,
    blend_alpha: float = 0.6,
    beta_shrink: float = 0.01,
    shrink_thresh: float = 0.6,
    rescale_genes: bool = True,
    gene_scale_min: float = 0.5,
    gene_scale_max: float = 1.5,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style pipeline.

    The routine works on **log‑CPM** values, builds an **adaptive Gaussian**
    kernel on a PCA embedding, performs **weighted‑cumulative diffusion**, and
    optionally applies a **low‑rank reconstruction**, **blending**, **gene‑wise
    rescaling** and **conditional shrinkage**.  The hyper‑parameters are tuned
    for the PBMC benchmark but can be overridden via the function arguments.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of neighbours for the graph.  If ``None`` defaults to
        ``max(10, int(0.015 * n_cells))``.
    t : int, optional
        Highest diffusion power to include (``None`` → ``3``).
    n_pca : int, optional
        Number of PCA dimensions for the graph (``None`` → ``min(50, n_hvg)``).
    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(4000, int(0.20 * n_genes))``.
    weight_decay : float ∈ (0, 1], default 0.7
        Geometric decay factor for the weighted‑cumulative diffusion.
    cumulative : bool, default True
        Use weighted‑cumulative diffusion when ``True``; otherwise a single
        diffusion of exactly ``t`` steps.
    lowrank_components : int or None, optional
        Number of singular vectors kept in the low‑rank post‑processing step.
        ``None`` → ``max(1, n_pca // 3)``.
    blend_alpha : float ∈ [0, 1], default 0.6
        Weight of the diffused matrix when blending with the raw log‑CPM matrix
        (``α·diffused + (1‑α)·raw``).  Smaller values give more smoothing.
    beta_shrink : float, default 0.01
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 0.6
        Upper bound for values that are considered “small” in the shrinkage step.
    rescale_genes : bool, default True
        Perform column‑wise re‑scaling to match the original gene totals
        (clipped to ``[gene_scale_min, gene_scale_max]``).
    gene_scale_min, gene_scale_max : float, default 0.5 / 1.5
        Bounds applied to per‑gene scaling factors.
    random_state : int or None, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores used for neighbour search / PCA.
    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float32 (required for subsequent NumPy ops)
    X_dense = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_dense.shape

    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(1, n_pca // 3)

    if verbose:
        print("[magic_denoise] data shape:", X_dense.shape)
        print("[magic_denoise] hyper‑parameters:")
        for k, v in {
            "knn": knn,
            "t": t,
            "n_pca": n_pca,
            "n_hvg": n_hvg,
            "weight_decay": weight_decay,
            "cumulative": cumulative,
            "lowrank_components": lowrank_components,
            "blend_alpha": blend_alpha,
            "beta_shrink": beta_shrink,
            "shrink_thresh": shrink_thresh,
            "rescale_genes": rescale_genes,
            "gene_scale_min": gene_scale_min,
            "gene_scale_max": gene_scale_max,
        }.items():
            print(f"   {k}: {v}")

    # --------------------------------------------------------------
    # 1️⃣  Log‑CPM transformation (library‑size normalisation + log1p)
    # --------------------------------------------------------------
    X_log = _log_cpm(X_dense, target_sum=1e4)

    # --------------------------------------------------------------
    # 2️⃣  Highly‑variable gene selection (variance on log‑CPM)
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_log, n_hvg)
    if verbose:
        print("[magic_denoise] HVG count:", hvgs.size)

    # --------------------------------------------------------------
    # 3️⃣  PCA on the selected genes (centered manually)
    # --------------------------------------------------------------
    if n_pca is None or n_pca <= 0 or n_pca >= hvgs.size:
        X_rep = X_log[:, hvgs]          # no dimensionality reduction
    else:
        # Manual centering – TruncatedSVD does *not* center internally
        X_centered = X_log[:, hvgs] - X_log[:, hvgs].mean(axis=0)
        svd = TruncatedSVD(
            n_components=n_pca,
            algorithm="randomized",
            n_iter=5,
            random_state=rnd,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # suppress possible convergence warnings
            X_rep = svd.fit_transform(X_centered)

    # --------------------------------------------------------------
    # 4️⃣  Build adaptive transition matrix from the embedding
    # --------------------------------------------------------------
    diff_op = _adaptive_transition_matrix(
        X_rep, knn=knn, n_jobs=n_jobs
    )

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the full log‑CPM matrix
    # --------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _weighted_cumulative_diffuse(
                X_log, diff_op, t, weight_decay=weight_decay
            )
        else:
            diffused = X_log.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_log.copy()

    # --------------------------------------------------------------
    # 6️⃣  Optional low‑rank reconstruction (helps suppress residual noise)
    # --------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank projection (k = {})".format(
                lowrank_components))
        diffused = _lowrank_approximation(
            diffused, lowrank_components, random_state=rnd
        )

    # --------------------------------------------------------------
    # 7️⃣  Blend with the original log‑CPM matrix (avoid over‑smoothing)
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α = {})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_log

    # --------------------------------------------------------------
    # 8️⃣  Inverse transform back to (raw‑scale) counts
    # --------------------------------------------------------------
    #   a) Inverse log1p → CPM
    cpm_est = np.expm1(diffused)                     # still float32
    #   b) Restore original library sizes while preserving row‑wise proportions
    libsize = X_dense.sum(axis=1, keepdims=True).astype(np.float32)  # shape (n_cells,1)
    row_sum = cpm_est.sum(axis=1, keepdims=True)    # sum of CPM per cell
    # avoid division by zero – a completely empty row would be pathological
    row_sum[row_sum == 0] = 1.0
    denoised = cpm_est * libsize / row_sum          # back to raw counts (float)

    # --------------------------------------------------------------
    # 9️⃣  Optional gene‑wise re‑balancing (clip a little to avoid extremes)
    # --------------------------------------------------------------
    if rescale_genes:
        if verbose:
            print("[magic_denoise] gene‑wise rescaling (clip [{}, {}])".format(
                gene_scale_min, gene_scale_max))
        denoised = _gene_sum_rescale(
            denoised,
            X_dense,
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
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Final safety – enforce non‑negativity and cast to float32
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    return denoised.astype(np.float32, copy=False)
