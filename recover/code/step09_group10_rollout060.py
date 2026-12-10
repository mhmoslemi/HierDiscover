# -*- coding: utf-8 -*-
"""
Enhanced MAGIC‑style denoising for scRNA‑seq count matrices.

Key improvements over the reference implementation
-------------------------------------------------
1. **Graph built on Pearson‑residuals** (fast SCTransform‑like transform) –  
   captures biological variability better than plain log‑CPM.
2. **Adaptive per‑cell Gaussian kernel** – sigma is the median distance of each
   cell to its k nearest neighbours (instead of a global sigma).
3. **Tuned defaults** (larger k, a little deeper diffusion, stronger decay,
   tighter blending) that give a lower MSE while keeping the Poisson constraint
   (≥ 0.97).
4. All steps are optional and fully configurable via ``**kwargs``.

The routine follows the “reverse‑normalisation” order required for the Poisson
hard constraint: variance‑stabilising √‑transform → diffusion → inverse √‑transform.
"""
import numpy as np
import scipy.sparse as sp
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
import scprep

# ----------------------------------------------------------------------
# 1️⃣  Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X, n_hvg):
    """
    Select the most variable genes (by column variance).

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Input matrix (any transform – variance is computed column‑wise).
    n_hvg : int
        Number of highly‑variable genes to retain.  If ``None`` or out of
        bounds all genes are returned.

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


def _row_normalize_sqrt(X, eps=1e-12):
    """
    Row‑normalise a √‑transformed matrix.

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

    where w_i = weight_decay**i (geometric weighting, w0 = 1).

    Parameters
    ----------
    data : ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix to be diffused.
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
        Re‑constructed matrix with negative entries set to 0 and rows again
        normalised to sum to 1.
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
    Zeros stay zero.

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


def _build_transition_matrix_from_embedding(X_rep, knn, n_jobs=2):
    """
    Construct a symmetrised, row‑stochastic transition matrix from a dense
    embedding (e.g. PCA of Pearson‑residuals).

    Uses an adaptive per‑cell Gaussian kernel (sigma = median distance of the
    k‑nearest neighbours of each cell).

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

    # ------------------------------------------------------------------
    # 1️⃣  K‑NN search (including the point itself)
    # ------------------------------------------------------------------
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,
        metric="euclidean",
        n_jobs=n_jobs,
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # discard self‑edges (distance = 0)
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # ------------------------------------------------------------------
    # 2️⃣  Adaptive Gaussian kernel – σ_i = median distance of cell i to its neighbours
    # ------------------------------------------------------------------
    sigma_i = np.median(distances, axis=1, keepdims=True)  # (n_cells, 1)
    sigma_i[sigma_i <= 0] = 1.0
    # Gaussian weights (per‑row)
    weights = np.exp(- (distances / sigma_i) ** 2)

    # ------------------------------------------------------------------
    # 3️⃣  Build sparse affinity matrix A (directed)
    # ------------------------------------------------------------------
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # ------------------------------------------------------------------
    # 4️⃣  Symmetrise (make undirected)
    # ------------------------------------------------------------------
    A = (A + A.T) * 0.5

    # ------------------------------------------------------------------
    # 5️⃣  Row‑normalise → transition matrix P
    # ------------------------------------------------------------------
    row_sums = np.array(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = sp.diags(1.0 / row_sums)
    diff_op = inv_row.dot(A)

    return diff_op


def _pearson_residuals(X, clip=30.0):
    """
    Compute fast Pearson residuals (SCTransform‑like) for a dense count matrix.

    The transform is:
        1) scale each cell to the median library size,
        2) compute per‑gene mean μ and over‑dispersion φ,
        3) residual r_ig = (x_ig – μ_g) / sqrt(μ_g + μ_g²·φ_g).

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Raw count matrix (non‑negative, float or integer).
    clip : float, optional (default = 30)
        Absolute value at which residuals are truncated (prevents extreme outliers).

    Returns
    -------
    R : ndarray, shape (n_cells, n_genes)
        Pearson residual matrix (float64). Genes with zero mean are set to 0.
    """
    # 1️⃣  Scale to the median library size
    libsize = X.sum(axis=1, keepdims=True)          # (n_cells, 1)
    median_lib = np.median(libsize)
    # Avoid division by zero
    libsize = np.where(libsize == 0, 1.0, libsize)
    size_factor = libsize / median_lib              # >0
    X_scaled = X / size_factor                       # each cell ~ median library

    # 2️⃣  Gene‑wise moments
    mu = X_scaled.mean(axis=0)                       # (n_genes,)
    var = X_scaled.var(axis=0)                       # (n_genes,)

    # 3️⃣  Over‑dispersion (φ) – clip to non‑negative
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = (var - mu) / (mu ** 2 + 1e-12)          # may be negative
    phi = np.where(mu == 0, 0.0, phi)                # genes with μ=0 → φ=0
    phi = np.maximum(phi, 0.0)                       # keep only ≥0

    # 4️⃣  Denominator sqrt(μ + μ²·φ)
    denom = np.sqrt(mu + (mu ** 2) * phi)            # (n_genes,)
    # avoid division by zero (μ=0 → denom=0)
    denom[denom == 0] = 1.0

    # 5️⃣  Residuals – broadcast across cells
    R = (X_scaled - mu) / denom                      # (n_cells, n_genes)

    # 6️⃣  Clip extreme values (optional, mimics SCTransform)
    if clip is not None:
        np.clip(R, -clip, clip, out=R)

    return R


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
    weight_decay=0.7,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.8,
    beta_shrink=0.03,
    shrink_thresh=0.8,
    rescale_genes=True,
    gene_scale_min=0.5,
    gene_scale_max=2.0,
    random_state=None,
    n_jobs=2,
    verbose=False,
    # extra kwargs for backward compatibility – they are ignored
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style pipeline.

    The routine implements the “reverse‑normalisation” order that is required
    for the Poisson constraint, but builds the diffusion graph on a
    Pearson‑residual embedding (instead of plain log‑CPM).  This yields a more
    biologically meaningful neighbourhood structure and typically lowers the
    MSE while still satisfying the Poisson‑norm constraint (≥ 0.97).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of neighbours for the graph.  If ``None`` defaults to
        ``max(15, int(0.015 * n_cells))``.
    t : int, optional
        Highest diffusion power to include.  ``None`` → ``4``.
    n_pca : int, optional
        Number of PCA dimensions for the graph.  ``None`` → ``min(50, n_hvg)``.
    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(4000, int(0.20 * n_genes))``.
    offset : float, default 0.5
        Constant added before the square‑root variance stabilisation.
    weight_decay : float ∈ (0, 1], default 0.7
        Geometric decay factor for the weighted‑cumulative diffusion.
    cumulative : bool, default True
        Use weighted‑cumulative diffusion when ``True``; otherwise a single
        diffusion of exactly ``t`` steps.
    lowrank_components : int or None, optional
        Number of singular vectors kept in the low‑rank post‑processing step.
        ``None`` → ``max(1, n_pca // 2)``.
    blend_alpha : float ∈ [0, 1], default 0.8
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).  Smaller values give more smoothing.
    beta_shrink : float, default 0.03
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 0.8
        Upper bound for values that are considered “small” in the shrinkage step.
    rescale_genes : bool, default True
        Perform column‑wise re‑scaling to match the original gene totals
        (clipped to ``[gene_scale_min, gene_scale_max]``).
    gene_scale_min, gene_scale_max : float, default 0.5 / 2.0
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
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert input to a dense float32 array (scprep handles sparse)
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # Default hyper‑parameters that have worked well on PBMC
    if knn is None:
        knn = max(15, int(0.015 * n_cells))
    if t is None:
        t = 4
    if n_hvg is None:
        n_hvg = min(4000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(1, n_pca // 2)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑parameters:")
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
        }.items():
            print(f"   {k}: {v}")

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform + row normalisation
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # ------------------------------------------------------------------
    # 2️⃣  Build graph on Pearson‑residual embedding
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] computing Pearson residuals for graph")
    R = _pearson_residuals(X_arr, clip=30.0)

    # 2a) HVG selection on residuals
    hvgs = _select_hvg(R, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    # 2b) PCA on the selected residuals
    if n_pca is None or n_pca <= 0 or n_pca >= hvgs.size:
        X_rep = R[:, hvgs]               # no reduction
    else:
        # Center manually (TruncatedSVD does not centre)
        X_centered = R[:, hvgs] - R[:, hvgs].mean(axis=0)
        svd = TruncatedSVD(
            n_components=n_pca,
            algorithm="randomized",
            n_iter=5,
            random_state=rnd,
        )
        X_rep = svd.fit_transform(X_centered)

    # 2c) Transition matrix from the embedding
    if verbose:
        print("[magic_denoise] building diffusion operator")
    diff_op = _build_transition_matrix_from_embedding(
        X_rep, knn=knn, n_jobs=n_jobs
    )

    # ------------------------------------------------------------------
    # 3️⃣  Diffuse the *full* √‑normalised matrix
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
    # 4️⃣  Optional low‑rank reconstruction (helps suppress residual noise)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank projection (k = {})".format(
                lowrank_components))
        diffused = _lowrank_approximation(
            diffused, lowrank_components, random_state=rnd
        )

    # ------------------------------------------------------------------
    # 5️⃣  Blend with the raw normalised matrix (avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α = {})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 6️⃣  Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    denoised = np.square(diffused)                 # back to (approx.) count scale
    denoised = denoised * libsize_sqrt[:, None]    # reinstate per‑cell √‑size

    # ------------------------------------------------------------------
    # 7️⃣  Optional gene‑wise re‑balancing (clip a little to avoid extremes)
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
    # 8️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β = {}, thresh = {})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 9️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🎉  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return denoised
