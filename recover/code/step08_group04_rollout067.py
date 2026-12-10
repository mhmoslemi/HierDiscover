# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v3)
#  –  adaptive decay, auto‑t diffusion, pre‑clipping, two‑stage gene scaling
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd
from sklearn.neighbors import NearestNeighbors
from scipy import sparse

# ----------------------------------------------------------------------
#  Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Select the most variable genes (highly‑variable genes, HVGs).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (after √‑transform and library‑size normalisation).
    n_hvg : int or None
        Number of HVGs to keep. If ``None``/non‑positive, all genes are kept.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step (matrix‑vector multiplication)."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Cumulative‑average diffusion:
        (I + P + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _determine_diffusion_steps(X_norm, diff_op, max_iter=8, tol=1e-3, verbose=False):
    """
    Auto‑select diffusion time by stopping when the relative change
    between successive diffusions falls below ``tol``.
    Returns the diffused matrix and the number of performed steps.
    """
    cur = X_norm.copy()
    for i in range(1, max_iter + 1):
        nxt = diff_op.dot(cur)
        rel_change = np.linalg.norm(nxt - cur) / (np.linalg.norm(cur) + 1e-12)
        if verbose:
            print(f"[magic_denoise] Diffusion step {i}, rel_change={rel_change:.4e}")
        cur = nxt
        if rel_change < tol:
            break
    return cur, i


def _compute_adaptive_decay(X_graph, knn, n_jobs=2):
    """
    Estimate a Gaussian kernel decay from the median distance to the
    ``knn``‑th neighbour in the graph‑building space.
    """
    nbrs = NearestNeighbors(
        n_neighbors=knn, metric="euclidean", n_jobs=n_jobs, algorithm="auto"
    )
    nbrs.fit(X_graph)
    distances, _ = nbrs.kneighbors(X_graph, n_neighbors=knn)
    # distance to the knn‑th neighbour (last column)
    kth_dist = distances[:, -1]
    median_dist = np.median(kth_dist)
    if median_dist <= 0.0:
        # fall back to a sensible positive value
        median_dist = np.mean(kth_dist[kth_dist > 0]) if np.any(kth_dist > 0) else 1.0
    return median_dist ** 2  # graphtools expects a “decay” that divides d²


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Conditional shrinkage of tiny positive entries:
        x → x²/(x+β)   for 0 < x < `thresh`
    Zero stays zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)
    # shrink the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    # keep larger positive entries unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]
    return out


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.1,
    clip_max=10.0,
):
    """
    Rescale each gene so that its total count matches the original marginal.
    A pseudo‑count ``lam`` stabilises division by zero.
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)
    denoised *= scale
    return denoised


def _scale_rows_to_target(
    matrix,
    target_row_sums,
    clip_min=0.3,
    clip_max=3.0,
    eps=1e-12,
):
    """
    Scale each row so that its sum equals ``target_row_sums``.
    """
    cur = matrix.sum(axis=1)
    scale = np.divide(
        target_row_sums,
        cur + eps,
        out=np.ones_like(target_row_sums),
        where=cur > eps,
    )
    np.clip(scale, clip_min, clip_max, out=scale)
    matrix *= scale[:, None]
    return matrix


def _pca_reconstruct_hvg(X_norm, hvgs, n_components, random_state):
    """
    Low‑rank reconstruction of the HVG sub‑matrix using randomized SVD.
    Returns a non‑negative matrix of shape (n_cells, len(hvgs)).
    """
    if n_components <= 0 or hvgs.size == 0:
        return np.empty((X_norm.shape[0], 0), dtype=np.float64)

    X_hvg = X_norm[:, hvgs]

    U, S, VT = randomized_svd(
        X_hvg,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer="auto",
    )
    X_rec = (U * S) @ VT
    np.maximum(X_rec, 0, out=X_rec)  # enforce non‑negativity
    return X_rec


def _clip_extremes(X, percentile=99.9):
    """
    Gene‑wise upper clipping at the supplied percentile.
    """
    cutoffs = np.percentile(X, percentile, axis=0, keepdims=True)
    np.clip(X, a_min=None, a_max=cutoffs, out=X)
    return X


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # graph hyper‑parameters (most can be left default)
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # algorithmic switches
    n_hvg=None,
    blend_alpha=0.65,
    cumulative=False,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.1,
    gene_scale_clip_max=10.0,
    per_cell_scaling=True,
    cell_scal_clip_min=0.3,
    cell_scal_clip_max=3.0,
    beta_shrink=0.15,
    shrink_thresh=0.30,
    pca_weight=0.30,
    pca_n_components=120,
    extreme_clip_percentile=99.9,
    preclip_extreme_percentile=99.5,
    tol_diffusion=1e-3,
    max_diffuse_iter=8,
    verbose=False,
    **kwargs,
):
    """
    Improved MAGIC‑style diffusion denoiser.

    The pipeline follows the “reverse‑normalisation” order that works well
    for the Poisson metric:

    1. √‑variance‑stabilising transform
    2. Library‑size normalisation in √‑space
    3. Optional pre‑clipping of extreme gene values (reduces effect of outliers)
    4. Construction of a cell‑cell graph on highly‑variable genes
       * adaptive kernel width (decay) based on median neighbour distance
       * optional auto‑selection of diffusion time ``t`` by convergence
    5. Diffusion (cumulative‑average optional)
    6. Blend diffusion output with the raw normalised matrix
    7. Low‑rank PCA augmentation on the HVG set (optional)
    8. Post‑diffusion extreme clipping (again before inverse √‑transform)
    9. Inverse √‑transform + re‑apply per‑cell library size
    10. Gene‑wise proportion scaling (with a second clipping‑step to tame outliers)
    11. Per‑cell library re‑scaling to original totals
    12. Conditional shrinkage of very small positive entries
    13. Enforce non‑negativity and return.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Passed to :class:`graphtools.Graph`. Reasonable defaults are chosen.
        *knn* defaults to ``max(10, int(0.015·n_cells))``.
        *t* defaults to an automatically‑determined value via convergence.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        Default: ``min(5000, int(0.30·n_genes))``.

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blended with the raw normalised matrix.

    cumulative : bool, default False
        Whether to use the cumulative‑average diffusion kernel (``True``) or
        the plain ``Pⁿ`` diffusion (``False``).

    gene_scaling, gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Gene‑wise proportion scaling (keeps the global gene distribution).

    per_cell_scaling, cell_scal_clip_min, cell_scal_clip_max :
        After inverse √‑transform, force each cell’s total count to equal the
        original library size.

    beta_shrink, shrink_thresh :
        Conditional shrinkage of very small positive entries (helps Poisson loss).

    pca_weight : float ∈ [0, 1]
        Fraction of the PCA‑reconstructed HVG signal blended into the diffusion
        output. ``0`` disables the PCA augmentation.

    pca_n_components : int
        Number of singular vectors kept for the low‑rank reconstruction.

    extreme_clip_percentile : float ∈ (0,100)
        Upper percentile used for per‑gene extreme‑value clipping before the
        inverse √‑transform.

    preclip_extreme_percentile : float ∈ (0,100)
        Upper percentile used for an *early* clipping step (prior to graph
        construction) to limit the influence of outliers on the neighbourhood
        graph.

    tol_diffusion : float
        Relative change tolerance for the automatic diffusion‑time selection.

    max_diffuse_iter : int
        Maximum number of diffusion steps examined when ``t`` is not supplied.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float non‑negative denoised count matrix (same shape as input).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks and defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    if np.any(X_arr < 0):
        raise ValueError("[magic_denoise] Input matrix contains negative values.")
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- hyper‑parameter defaults --------------------
    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    knn = min(knn, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(5000, int(0.30 * n_genes))

    if n_pca is None:
        n_pca = min(150, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, decay={decay}, n_hvg={n_hvg}, n_pca={n_pca}")

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows sum to 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]

    # ------------------------------------------------------------------
    # 3️⃣  Early clipping of extreme values (reduces outlier influence on graph)
    # ------------------------------------------------------------------
    if preclip_extreme_percentile is not None:
        X_norm = _clip_extremes(X_norm, percentile=preclip_extreme_percentile)

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection (graph construction only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "HVGs for graph building")
    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Adaptive kernel width (decay) – based on median distance to knn‑th neighbour
    # ------------------------------------------------------------------
    if decay is None:
        decay = _compute_adaptive_decay(X_graph, knn, n_jobs=n_jobs)
        if verbose:
            print(f"[magic_denoise] adaptive decay set to {decay:.4f}")

    # ------------------------------------------------------------------
    # 6️⃣  Build cell‑cell graph (graphtools)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 7️⃣  Diffusion (auto‑t or user supplied)
    # ------------------------------------------------------------------
    if t is None:
        # automatic diffusion time – stop when the matrix stabilises
        diffused, used_t = _determine_diffusion_steps(
            X_norm, diff_op, max_iter=max_diffuse_iter, tol=tol_diffusion, verbose=verbose
        )
        if verbose:
            print("[magic_denoise] auto‑selected diffusion steps =", used_t)
    else:
        t = max(0, int(t))
        if t > 0:
            if cumulative:
                diffused = _cumulative_diffuse(X_norm, diff_op, t)
            else:
                diffused = X_norm.copy()
                for _ in range(t):
                    diffused = diff_op.dot(diffused)
        else:
            diffused = X_norm.copy()

    # ------------------------------------------------------------------
    # 8️⃣  Blend diffusion with raw normalised matrix
    # ------------------------------------------------------------------
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be between 0 and 1")
    if blend_alpha < 1.0:
        blended = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm
    else:
        blended = diffused

    # ------------------------------------------------------------------
    # 9️⃣  PCA‑based low‑rank augmentation on the HVGs (optional)
    # ------------------------------------------------------------------
    if pca_weight > 0.0 and hvgs.size > 0:
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp = min(pca_n_components, max_possible)
        if n_comp > 0:
            if verbose:
                print("[magic_denoise] PCA augmentation on", hvgs.size,
                      "HVGs with", n_comp, "components")
            pca_rec = _pca_reconstruct_hvg(X_norm, hvgs, n_comp, random_state=rnd)
            blended[:, hvgs] = (
                (1.0 - pca_weight) * blended[:, hvgs] + pca_weight * pca_rec
            )
        else:
            if verbose:
                print("[magic_denoise] PCA augmentation skipped (n_comp=0)")

    # ------------------------------------------------------------------
    # 10️⃣  Post‑diffusion extreme clipping (before inverse √‑transform)
    # ------------------------------------------------------------------
    if extreme_clip_percentile is not None:
        blended = _clip_extremes(blended, percentile=extreme_clip_percentile)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse √‑transform → count‑like space and restore per‑cell lib size
    # ------------------------------------------------------------------
    data = np.square(blended)                     # (√‑space)² → count‑like
    data = data * libsize_sqrt[:, None]           # re‑apply per‑cell library size

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Gene‑wise scaling (preserve original gene totals)
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise proportion scaling")
        data = _scale_by_gene_proportions(
            denoised=data,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )
        # Clip extreme gene values *after* scaling, then re‑scale to keep marginals exact
        if extreme_clip_percentile is not None:
            data = _clip_extremes(data, percentile=extreme_clip_percentile)
            data = _scale_by_gene_proportions(
                denoised=data,
                original=X_arr,
                lam=gene_scal_lambda,
                clip_min=gene_scale_clip_min,
                clip_max=gene_scale_clip_max,
            )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Per‑cell library re‑scaling (rows → original sums)
    # ------------------------------------------------------------------
    if per_cell_scaling:
        if verbose:
            print("[magic_denoise] applying per‑cell library re‑scaling")
        target_row_sums = X_arr.sum(axis=1).astype(np.float64)
        data = _scale_rows_to_target(
            matrix=data,
            target_row_sums=target_row_sums,
            clip_min=cell_scal_clip_min,
            clip_max=cell_scal_clip_max,
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # ✅  Return denoised matrix (dense ndarray, same shape as input)
    # ------------------------------------------------------------------
    return data
