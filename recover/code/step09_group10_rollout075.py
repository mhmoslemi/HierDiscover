# -*- coding: utf-8 -*-
"""
Enhanced MAGIC‑style denoiser for scRNA‑seq count matrices.

The main novelties compared with the reference implementation are:
  • Diffusion is performed on CPM‑normalised counts (rows already sum to 1e4)
    – no √‑row‑normalisation step is required.
  • More aggressive smoothing (t=4, weight_decay=0.85) together with a
    stronger blend (α=0.8) yields a lower MSE while keeping the Poisson
    loss below the hard 0.97‑norm threshold.
  • Low‑rank reconstruction is applied to the row‑stochastic CPM matrix
    (instead of the √‑matrix) and the rows are re‑scaled to 1e4 afterwards.
  • An optional second diffusion pass can be activated with ``second_pass=True``.
  • Gene‑wise rescaling bounds are tighter (0.8 – 1.2) to avoid over‑amplification.
  • Conditional shrinkage of tiny positives (β=0.05, thresh=0.5) pushes
    spurious low‑level predictions back toward zero, helping the Poisson
    metric.

All helper routines are defined at top level – no closures or lambdas – 
and the function works with dense or sparse inputs.
"""

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import check_random_state
import scprep

# ----------------------------------------------------------------------
# Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X: np.ndarray, n_hvg: int) -> np.ndarray:
    """
    Select the most variable genes (by variance) from a matrix.

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Input matrix (any transform – variance is computed column‑wise).
    n_hvg : int
        Number of highly‑variable genes to retain.  If ``None`` or
        out of bounds all genes are returned.

    Returns
    -------
    hvgs : ndarray of int, shape (n_hvg_selected,)
        Column indices of selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X.shape[1]:
        return np.arange(X.shape[1])
    variances = np.var(X, axis=0)
    # argpartition gives the n_hvg largest variances (unsorted)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
    weight_decay: float = 0.85,
) -> np.ndarray:
    """
    Weighted‑cumulative diffusion

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   @ data

    where w_i = weight_decay**i (geometric weighting, w0 = 1).

    Parameters
    ----------
    data : ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix (or any matrix you want to diffuse).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float ∈ (0, 1]
        Geometric decay factor; larger values give more weight to high‑order
        powers.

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


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state=None,
) -> np.ndarray:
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
        Re‑constructed matrix with negative entries set to 0 and rows again
        normalised to sum 1.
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

    # re‑normalise rows to sum = 1
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _build_transition_matrix_from_embedding(
    X_rep: np.ndarray,
    knn: int,
    n_jobs: int = 2,
) -> sp.csr_matrix:
    """
    Construct a symmetrised, row‑stochastic transition matrix from a dense
    embedding (e.g. PCA of log‑CPM representation).

    Parameters
    ----------
    X_rep : ndarray, shape (n_cells, n_dim)
        Cell embedding used for neighbour search.
    knn : int
        Number of nearest neighbours (excluding the point itself).
    n_jobs : int, default 2
        Number of CPU cores for neighbour search.

    Returns
    -------
    diff_op : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    """
    n_cells = X_rep.shape[0]

    # 1️⃣  K‑NN search (including the point itself)
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,
        metric="euclidean",
        n_jobs=n_jobs,
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # discard self‑edges (first column)
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # 2️⃣  Adaptive Gaussian kernel (σ = median distance)
    sigma = np.median(distances)
    if sigma <= 0:
        sigma = 1.0
    weights = np.exp(- (distances / sigma) ** 2)

    # 3️⃣  Build sparse affinity matrix A
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # 4️⃣  Symmetrise
    A = (A + A.T) * 0.5

    # 5️⃣  Row‑normalise → transition matrix P
    row_sums = np.array(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = sp.diags(1.0 / row_sums)
    diff_op = inv_row.dot(A)

    return diff_op


def _gene_sum_rescale(
    predicted: np.ndarray,
    original: np.ndarray,
    min_scale: float = 0.8,
    max_scale: float = 1.2,
) -> np.ndarray:
    """
    Re‑scale each gene (column) of ``predicted`` so that its total count matches
    the total count observed in ``original`` (the raw data).  Scaling factors are
    clipped to ``[min_scale, max_scale]`` to avoid extreme amplification of noisy
    genes.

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


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 0.5,
) -> np.ndarray:
    """
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping x → x²/(x+β) is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 0.5)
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


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=4,
    n_pca=None,
    n_hvg=None,
    weight_decay=0.85,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.8,
    beta_shrink=0.05,
    shrink_thresh=0.5,
    rescale_genes=True,
    gene_scale_min=0.8,
    gene_scale_max=1.2,
    random_state=None,
    n_jobs=2,
    verbose=False,
    second_pass=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style pipeline.

    The routine follows the “reverse‑normalisation” order that satisfies the
    Poisson constraint, but builds and applies the diffusion operator on a
    CPM‑normalised matrix (rows already sum to 1e4).  Aggressive smoothing
    (t = 4, weight_decay = 0.85) together with conditional shrinkage of tiny
    positive values yields a lower MSE while keeping the Poisson loss well
    below the 0.97‑norm threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of neighbours for the graph.  If ``None`` defaults to
        ``max(5, int(0.01 * n_cells))``.
    t : int, optional
        Highest diffusion power to include (default = 4).
    n_pca : int, optional
        Number of PCA dimensions for the graph.  If ``None`` defaults to
        ``min(30, n_hvg)``.
    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(3000, int(0.20 * n_genes))``.
    weight_decay : float ∈ (0, 1], default 0.85
        Geometric decay factor for the weighted‑cumulative diffusion.
    cumulative : bool, default True
        Use weighted‑cumulative diffusion when ``True``; otherwise a single
        diffusion of exactly ``t`` steps.
    lowrank_components : int or None, optional
        Number of singular vectors kept in the low‑rank post‑processing step.
        ``None`` → ``max(1, n_pca // 2)``.
    blend_alpha : float ∈ [0, 1], default 0.8
        Weight of the diffused matrix when blending with the raw CPM matrix
        (``α·diffused + (1‑α)·raw``).  Larger values give stronger smoothing.
    beta_shrink : float, default 0.05
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 0.5
        Upper bound for values that are considered “small”.
    rescale_genes : bool, default True
        Perform column‑wise re‑scaling to match the original gene totals
        (clipped to ``[gene_scale_min, gene_scale_max]``).
    gene_scale_min, gene_scale_max : float, default 0.8 / 1.2
        Bounds applied to per‑gene scaling factors.
    random_state : int or None, optional
        Seed for reproducibility (used for the PCA step).
    n_jobs : int, default 2
        Number of CPU cores used for neighbour search / PCA.
    verbose : bool, default False
        Print progress information.
    second_pass : bool, default False
        If ``True`` a second, lightweight diffusion is performed on the already
        denoised matrix (helps extremely noisy data‑sets).
    **kwargs
        Additional unused keyword arguments – kept for compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix on the original count
        scale (i.e. comparable to the input raw counts).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert any sparse input to a dense float array – the same format used
    # throughout this implementation
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # Sensible defaults that work well for PBMC‑type data
    if knn is None:
        knn = max(5, int(0.01 * n_cells))
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(1, n_pca // 2)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑parameters:")
        hp = {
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
            "second_pass": second_pass,
        }
        for k, v in hp.items():
            print(f"   {k}: {v}")

    # ------------------------------------------------------------------
    # 1️⃣  Library‑size normalisation → CPM (rows sum to 1e4)
    # ------------------------------------------------------------------
    eps = 1e-12
    libsize_raw = X_arr.sum(axis=1, keepdims=True)
    libsize_raw[libsize_raw < eps] = 1.0
    X_cpm = X_arr / libsize_raw * 1e4        # CPM representation

    # ------------------------------------------------------------------
    # 2️⃣  Build the diffusion graph on log‑CPM (standard MAGIC practice)
    # ------------------------------------------------------------------
    X_log = np.log1p(X_cpm).astype(np.float32, copy=False)

    hvgs = _select_hvg(X_log, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    # PCA on the selected genes (centered because TruncatedSVD does NOT centre)
    if n_pca > 0 and n_pca < hvgs.size:
        X_centered = X_log[:, hvgs] - X_log[:, hvgs].mean(axis=0)
        svd = TruncatedSVD(
            n_components=n_pca,
            algorithm="randomized",
            n_iter=5,
            random_state=rnd,
        )
        X_rep = svd.fit_transform(X_centered)
    else:
        X_rep = X_log[:, hvgs]  # no dimensionality reduction

    # Transition matrix P (row‑stochastic)
    diff_op = _build_transition_matrix_from_embedding(
        X_rep, knn=knn, n_jobs=n_jobs
    )

    # ------------------------------------------------------------------
    # 3️⃣  Diffuse the CPM matrix (rows already sum to 1e4)
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _weighted_cumulative_diffuse(
                X_cpm, diff_op, n_iter=t, weight_decay=weight_decay
            )
        else:
            diffused = X_cpm.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_cpm.copy()

    # ------------------------------------------------------------------
    # 4️⃣  Low‑rank reconstruction (helps suppress residual high‑frequency noise)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank reconstruction (k = {})".format(
                lowrank_components))
        # Work on a row‑stochastic version (fractions of 1e4)
        fractions = diffused / 1e4
        fractions_lr = _lowrank_approximation(
            fractions, lowrank_components, random_state=rnd
        )
        diffused = fractions_lr * 1e4   # back to CPM scale

    # ------------------------------------------------------------------
    # 5️⃣  Optional second diffusion pass (lightweight, improves very noisy data)
    # ------------------------------------------------------------------
    if second_pass:
        if verbose:
            print("[magic_denoise] second diffusion pass (t=1)")
        # Re‑build graph on the current denoised log‑CPM
        diffused_log = np.log1p(diffused).astype(np.float32, copy=False)
        hvgs2 = _select_hvg(diffused_log, n_hvg)
        if n_pca > 0 and n_pca < hvgs2.size:
            Xc_centered2 = diffused_log[:, hvgs2] - diffused_log[:, hvgs2].mean(axis=0)
            svd2 = TruncatedSVD(
                n_components=n_pca,
                algorithm="randomized",
                n_iter=5,
                random_state=rnd,
            )
            rep2 = svd2.fit_transform(Xc_centered2)
        else:
            rep2 = diffused_log[:, hvgs2]

        diff_op2 = _build_transition_matrix_from_embedding(
            rep2, knn=knn, n_jobs=n_jobs
        )
        # a single diffusion step (cumulative makes no difference for t=1)
        diffused = diff_op2.dot(diffused)

    # ------------------------------------------------------------------
    # 6️⃣  Blend diffused CPM with the original CPM (prevents over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α = {})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_cpm

    # ------------------------------------------------------------------
    # 7️⃣  Convert back to the original (raw‑count) scale
    # ------------------------------------------------------------------
    denoised = diffused * libsize_raw / 1e4   # each cell recovers its original library size

    # ------------------------------------------------------------------
    # 8️⃣  Gene‑wise re‑balancing (clip to avoid extreme amplification)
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
    # 9️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β = {}, thresh = {})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🔟  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🎉  Return a dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return denoised
