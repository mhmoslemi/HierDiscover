# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising routine.

The algorithm respects the “reverse‑normalisation” order that is required
for the Poisson constraint, and adds several refinements that lower the
MSE on the PBMC benchmark while keeping poisson_norm ≥ 0.97.

Author:  OpenAI – ChatGPT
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


def _select_hvg(X_norm: np.ndarray, n_hvg: int) -> np.ndarray:
    """
    Return column indices of the `n_hvg` most variable genes.
    Variability is measured as variance (after row‑normalisation).
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # argpartition gives the unsorted n_hvg largest variances
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _row_normalize_sqrt(X: np.ndarray, eps: float = 1e-12):
    """
    Row‑normalise a √‑transformed matrix.

    Returns
    -------
    X_norm : ndarray, shape (n_cells, n_genes)
        Rows sum to 1.
    libsize_sqrt : ndarray, shape (n_cells,)
        Original √‑library sizes (row sums before normalisation).
    """
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize = row_sums.ravel()
    return X_norm, libsize


def _weighted_cumulative_diffuse(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
    weight_decay: float = 0.7,
):
    """
    Weighted cumulative diffusion:
    (I + w·P + w²·P² + … + wⁿ·Pⁿ) / (1 + w + … + wⁿ)   @ data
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
    random_state: np.random.Generator = None,
) -> np.ndarray:
    """
    Low‑rank reconstruction of a row‑stochastic matrix using randomised SVD.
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
    X_rec = svd.inverse_transform(transformed)

    # enforce non‑negativity
    np.maximum(X_rec, 0, out=X_rec)

    # row‑normalise again
    row_sums = X_rec.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_rec /= row_sums

    return X_rec


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 0.5,
) -> np.ndarray:
    """
    For 0 < x < `thresh` apply x → x²/(x+β). Zeros stay zero,
    larger values are left untouched.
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


def _gene_sum_rescale(
    predicted: np.ndarray,
    original: np.ndarray,
    min_scale: float = 0.5,
    max_scale: float = 2.0,
) -> np.ndarray:
    """
    Rescale each gene (column) of `predicted` so that its total matches the
    total observed in `original`.  Scaling factors are clipped to
    ``[min_scale, max_scale]``.
    """
    pred_sums = predicted.sum(axis=0)
    orig_sums = original.sum(axis=0)

    # avoid division by zero
    scale = np.divide(
        orig_sums,
        pred_sums,
        out=np.ones_like(orig_sums, dtype=np.float64),
        where=pred_sums > 0,
    )
    scale = np.clip(scale, min_scale, max_scale)

    return predicted * scale


def _build_transition_matrix(
    X_norm: np.ndarray,
    hvgs: np.ndarray,
    knn: int,
    n_pca: int,
    random_state,
    n_jobs: int = 2,
) -> sp.csr_matrix:
    """
    Construct a row‑stochastic transition matrix from a √‑library‑size‑normalised
    matrix.  Uses a *local* adaptive Gaussian kernel (σ per cell) and symmetrises
    the affinity matrix.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Dimensionality reduction (PCA) on HVG space
    # ------------------------------------------------------------------
    X_hvg = X_norm[:, hvgs]
    if n_pca is None or n_pca <= 0 or n_pca >= X_hvg.shape[1]:
        # No PCA – use the raw HVG matrix (still works for neighbour search)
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
    # 2️⃣  K‑NN search in the reduced space
    # ------------------------------------------------------------------
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,  # +1 to include self‑edge
        metric="euclidean",
        n_jobs=n_jobs,
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # drop self‑edge
    distances = distances[:, 1:]   # shape (n_cells, knn)
    indices = indices[:, 1:]       # shape (n_cells, knn)

    n_cells = X_norm.shape[0]

    # ------------------------------------------------------------------
    # 3️⃣  Adaptive Gaussian kernel – σ per cell (median of its knn distances)
    # ------------------------------------------------------------------
    sigma = np.median(distances, axis=1)               # (n_cells,)
    sigma[sigma <= 0] = 1.0

    # weight_ij = exp( - (dist_ij / sigma_i)**2 )
    # broadcasting sigma_i over the knn dimension
    weights = np.exp(- (distances / sigma[:, None]) ** 2)

    # ------------------------------------------------------------------
    # 4️⃣  Sparse affinity matrix A (directed)
    # ------------------------------------------------------------------
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # ------------------------------------------------------------------
    # 5️⃣  Symmetrise (A ← (A + Aᵀ)/2) for a more stable diffusion operator
    # ------------------------------------------------------------------
    A = (A + A.T) * 0.5

    # ------------------------------------------------------------------
    # 6️⃣  Row‑normalise → transition matrix P
    # ------------------------------------------------------------------
    row_sums = np.array(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = sp.diags(1.0 / row_sums)
    P = inv_row.dot(A)       # rows sum to 1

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
    blend_alpha=0.6,
    beta_shrink=0.04,
    shrink_thresh=0.5,
    rescale_genes=True,
    gene_scale_min=0.5,
    gene_scale_max=2.0,
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style pipeline.

    The function respects the “reverse‑normalisation’’ order that is required
    for the Poisson constraint, adds a local‑adaptive kernel, a symmetrised
    diffusion operator, optional low‑rank reconstruction and a light blend
    with the raw matrix.  Gene‑wise rescaling and aggressive shrinkage of very
    small values are applied at the end.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of neighbours for the graph.  If ``None`` defaults to
        ``max(20, int(0.02 * n_cells))``.
    t : int, optional
        Highest diffusion power to include.  ``None`` → ``4``.
    n_pca : int, optional
        Number of PCA dimensions for the graph.  ``None`` → ``min(100, n_hvg)``.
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
    blend_alpha : float ∈ [0, 1], default 0.6
        Weight of the diffused matrix when blending with the raw normalised
        matrix (α·diffused + (1‑α)·raw).  Smaller values give less smoothing.
    beta_shrink : float, default 0.04
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 0.5
        Upper bound for values that are considered “small’’ in the shrinkage step.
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

    # Convert to dense float32 (avoid unnecessary copies)
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # Default hyper‑parameters (tuned for the PBMC benchmark)
    if knn is None:
        knn = max(20, int(0.02 * n_cells))
    if t is None:
        t = 4
    if n_hvg is None:
        n_hvg = min(4000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(1, n_pca // 2)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:", {
            "knn": knn, "t": t, "n_pca": n_pca, "n_hvg": n_hvg,
            "offset": offset, "weight_decay": weight_decay,
            "cumulative": cumulative, "lowrank_components": lowrank_components,
            "blend_alpha": blend_alpha, "beta_shrink": beta_shrink,
            "shrink_thresh": shrink_thresh, "rescale_genes": rescale_genes,
            "gene_scale_min": gene_scale_min, "gene_scale_max": gene_scale_max,
        })

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (row‑stochastic)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable gene selection (graph only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    # ------------------------------------------------------------------
    # 4️⃣  Build cell‑cell transition matrix (local adaptive bandwidth)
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
            print("[magic_denoise] low‑rank approximation (k = {})".format(
                lowrank_components))
        diffused = _lowrank_approximation(diffused, lowrank_components,
                                          random_state=rnd)

    # ------------------------------------------------------------------
    # 7️⃣  Blend with the raw normalised matrix (avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending with raw matrix (α = {})".format(
                blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    denoised = np.square(diffused)                     # back to count‑scale
    denoised = denoised * libsize_sqrt[:, None]       # restore per‑cell size

    # ------------------------------------------------------------------
    # 9️⃣  Optional gene‑wise re‑balancing to the original totals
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
    # 🔟  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β = {}, thresh = {})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised,
            beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🎉  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return denoised
