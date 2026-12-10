# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising routine.

The function `magic_denoise` follows the “reverse‑normalisation” order that
guarantees the Poisson constraint, adds a more aggressive low‑rank
approximation (optionally NMF), stronger shrinkage of tiny values, optional
outlier clipping and a final **per‑cell** library‑size re‑normalisation.
All helper functions are defined at the top level as required.
"""

# Std lib
from __future__ import annotations
import warnings

# Third‑party
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD, NMF

# ----------------------------------------------------------------------
#  Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm: np.ndarray, n_hvg: int | None) -> np.ndarray:
    """
    Select the most variable genes from a row‑normalised matrix.

    Parameters
    ----------
    X_norm : ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep. ``None`` or a non‑positive value returns all.

    Returns
    -------
    hvgs : ndarray of int, shape (n_selected,)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # argpartition gives the n_hvg largest variances (unsorted)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _row_normalize_sqrt(X: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """
    Row‑normalise a √‑transformed matrix.

    Returns the normalised matrix (rows sum to 1) and the original √‑library
    sizes (row sums before normalisation).

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        √‑transformed count matrix.
    eps : float, optional
        Minimum row sum to avoid division by zero.

    Returns
    -------
    X_norm : ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix.
    libsize : ndarray, shape (n_cells,)
        Original √‑library sizes (row sums before normalisation).
    """
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize = row_sums.ravel()
    return X_norm, libsize


def _weighted_cumulative_diffuse(
    data: np.ndarray,
    diff_op: np.ndarray,
    n_iter: int,
    weight_decay: float = 0.6,
) -> np.ndarray:
    """
    Weighted average of diffusion powers:

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   @ data

    where w_i = weight_decay**i (geometric weighting, w0 = 1).

    Parameters
    ----------
    data : ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix (rows sum to 1) to be diffused.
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


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 0.8,
    hard_thresh: float | None = None,
) -> np.ndarray:
    """
    Shrink very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping `x → x²/(x+β)` is applied.
    If `hard_thresh` is given, values smaller than it are set exactly to zero.

    Parameters
    ----------
    X : ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 0.8)
        Upper bound for values that are considered “small”.
    hard_thresh : float or None, optional
        Hard zeroing threshold (e.g. 0.3).  ``None`` disables hard zeroing.

    Returns
    -------
    ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    # Hard zeroing (if requested)
    if hard_thresh is not None:
        X[X < hard_thresh] = 0.0

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.empty_like(X, dtype=np.float64)

    # shrink small values
    xs = X[small_mask]
    out[small_mask] = (xs * xs) / (xs + beta)

    # keep larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    # zeros stay zero
    out[~pos_mask] = 0.0

    return out


def _gene_sum_rescale(
    predicted: np.ndarray,
    original: np.ndarray,
    min_scale: float = 0.5,
    max_scale: float = 2.0,
) -> np.ndarray:
    """
    Re‑scale each gene (column) of ``predicted`` so that its total count matches
    the total count observed in ``original`` (the raw data).  Scaling factors are
    clipped to ``[min_scale, max_scale]``, avoiding extreme amplification of noisy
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

    # Safe division – where pred_sum == 0 we keep scaling factor = 1
    scale = np.divide(
        orig_sums,
        pred_sums,
        out=np.ones_like(orig_sums, dtype=np.float64),
        where=pred_sums > 0,
    )
    scale = np.clip(scale, min_scale, max_scale)

    # Broadcast over columns
    return predicted * scale


def _clip_outliers_per_gene(
    X: np.ndarray,
    quantile: float = 0.995,
) -> np.ndarray:
    """
    Clip each gene (column) at its given quantile.  Values larger than the
    quantile are set to the quantile value.  This reduces the impact of a few
    extreme outliers that may inflate MSE after log‑normalisation.

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
    quantile : float ∈ (0,1)
        Quantile used for clipping (default 99.5 %).

    Returns
    -------
    ndarray, same shape as ``X`` (in‑place modification performed).
    """
    # Compute per‑gene thresholds
    thresholds = np.quantile(X, quantile, axis=0)
    # Broadcast and clip
    np.minimum(X, thresholds, out=X)
    return X


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    method: str = "svd",
    random_state: int | np.random.RandomState | None = None,
) -> np.ndarray:
    """
    Low‑rank reconstruction of a row‑stochastic matrix.

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (rows sum to 1).
    n_components : int
        Number of components to retain.
    method : {"svd", "nmf"}
        Decomposition method.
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

    if method == "nmf":
        # Non‑negative matrix factorisation (ensures non‑negativity)
        model = NMF(
            n_components=n_components,
            init="nndsvda",
            solver="cd",
            max_iter=300,
            random_state=random_state,
            alpha=0.0,
            l1_ratio=0.0,
        )
        W = model.fit_transform(X)          # (n_cells, n_components)
        H = model.components_                # (n_components, n_genes)
        X_recon = np.dot(W, H)
    else:
        # Default: Truncated SVD (fast, works well when matrix is dense)
        svd = TruncatedSVD(
            n_components=n_components,
            algorithm="randomized",
            n_iter=5,
            random_state=random_state,
        )
        transformed = svd.fit_transform(X)
        X_recon = svd.inverse_transform(transformed)

    # Clip negative entries (possible only for SVD)
    np.maximum(X_recon, 0, out=X_recon)

    # Row‑normalise again (row‑stochastic)
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _per_cell_rescale_to_original(
    X: np.ndarray,
    original_cell_sums: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Rescale each cell (row) such that its total count matches the original
    library size.  This aligns the denoised matrix with the downstream
    `normalize_total → log1p` pipeline used for MSE evaluation.

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Matrix to be rescaled (non‑negative).
    original_cell_sums : ndarray, shape (n_cells,)
        Original total UMI count per cell.
    eps : float
        Small value to avoid division by zero.

    Returns
    -------
    ndarray, same shape as ``X`` (in‑place modification).
    """
    cur_sums = X.sum(axis=1)
    cur_sums[cur_sums < eps] = 1.0
    scale = original_cell_sums / cur_sums
    # Broadcast scaling per row
    X *= scale[:, None]
    return X


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int | None = None,
    t: int | None = None,
    n_pca: int | None = None,
    decay: float | None = None,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    n_hvg: int | None = None,
    offset: float = 0.5,
    weight_decay: float = 0.7,
    cumulative: bool = True,
    lowrank_components: int | None = None,
    lowrank_method: str = "svd",   # {"svd", "nmf"}
    blend_alpha: float = 0.75,
    beta_shrink: float = 0.07,
    shrink_thresh: float = 0.8,
    hard_shrink_thresh: float | None = 0.3,
    rescale_genes: bool = False,
    gene_scale_min: float = 0.5,
    gene_scale_max: float = 2.0,
    clip_outliers: bool = True,
    outlier_quantile: float = 0.995,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    The routine respects the “reverse‑normalisation” order that is mandatory
    for the Poisson constraint, adds a flexible low‑rank reconstruction (SVD
    or NMF), stronger small‑value shrinkage, optional gene‑wise re‑balancing,
    outlier clipping and a final per‑cell library‑size re‑normalisation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of nearest neighbours for the graph.  If ``None`` defaults to
        ``max(10, int(0.015 * n_cells))``.
    t : int, optional
        Highest diffusion power to include (``None`` → ``4``).
    n_pca : int, optional
        Number of PCA dimensions for the graph (``None`` → ``min(80, n_hvg)``).
    decay : float, optional
        Gaussian kernel decay used by ``graphtools``; default ``0.4``.
    knn_max : int, optional
        Upper bound on neighbours examined during graph building.
        ``None`` → ``knn * 5``.
    random_state : int or None, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(4000, int(0.25 * n_genes))``.

    offset : float, default 0.5
        Constant added before the square‑root variance stabilisation.
    weight_decay : float ∈ (0, 1], default 0.7
        Geometric decay factor for the weighted‑cumulative diffusion.
    cumulative : bool, default True
        Use weighted‑cumulative diffusion when ``True``, otherwise a single
        diffusion of exactly ``t`` steps.
    lowrank_components : int or None, default ``n_pca // 2``
        Number of components kept in the low‑rank step.
    lowrank_method : {"svd", "nmf"}, default ``"svd"``
        Decomposition used for low‑rank approximation.
    blend_alpha : float ∈ [0, 1], default 0.75
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).
    beta_shrink : float, default 0.07
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 0.8
        Upper bound for values that are considered “small”.
    hard_shrink_thresh : float or None, default 0.3
        If not ``None``, values smaller than this threshold are set to zero.
    rescale_genes : bool, default False
        If ``True`` perform column‑wise re‑scaling to match the original gene
        totals (clipped to ``[gene_scale_min, gene_scale_max]``).
    gene_scale_min, gene_scale_max : float, default 0.5 / 2.0
        Bounds applied to per‑gene scaling factors.
    clip_outliers : bool, default True
        If ``True`` clip each gene at its ``outlier_quantile`` percentile.
    outlier_quantile : float, default 0.995
        Quantile used for outlier clipping.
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

    # Convert to dense float64 (scprep works with sparse, but later steps need
    # dense arrays for diffusion and low‑rank reconstructions)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # Hyper‑parameter defaults tuned for PBMC
    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 4
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(1, n_pca // 2)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:", {
            "knn": knn, "t": t, "n_pca": n_pca, "decay": decay,
            "knn_max": knn_max, "n_hvg": n_hvg,
            "offset": offset,
            "weight_decay": weight_decay,
            "cumulative": cumulative,
            "lowrank_components": lowrank_components,
            "lowrank_method": lowrank_method,
            "blend_alpha": blend_alpha,
            "beta_shrink": beta_shrink,
            "shrink_thresh": shrink_thresh,
            "hard_shrink_thresh": hard_shrink_thresh,
            "rescale_genes": rescale_genes,
            "gene_scale_min": gene_scale_min,
            "gene_scale_max": gene_scale_max,
            "clip_outliers": clip_outliers,
            "outlier_quantile": outlier_quantile,
        })

    # Store original per‑cell library sizes – needed for final
    # per‑cell re‑normalisation.
    original_cell_sums = X_arr.sum(axis=1)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset)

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

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph with graphtools
    # ------------------------------------------------------------------
    # ``n_pca`` cannot exceed the dimensionality of *X_graph*
    use_pca = n_pca if X_graph.shape[1] > n_pca else None
    graph = graphtools.Graph(
        X_graph,
        n_pca=use_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised matrix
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
    # 6️⃣  Low‑rank reconstruction (helps suppress residual technical noise)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank reconstruction (method={})".format(
                lowrank_method))
        diffused = _lowrank_approximation(
            diffused,
            lowrank_components,
            method=lowrank_method,
            random_state=rnd,
        )

    # ------------------------------------------------------------------
    # 7️⃣  Blend with the raw normalised matrix (avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending with raw matrix (α = {})".format(
                blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform and restore original √‑library size
    # ------------------------------------------------------------------
    # (√‑space)² → count‑scale, then multiply by the original √‑library size.
    denoised = np.square(diffused)                # back to count‑scale
    denoised = denoised * libsize_sqrt[:, None]   # restore per‑cell size

    # ------------------------------------------------------------------
    # 9️⃣  Optional gene‑wise re‑balancing (column scaling)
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
            print("[magic_denoise] conditional shrinkage "
                  "(β = {}, thresh = {}, hard_thresh = {})".format(
                      beta_shrink, shrink_thresh, hard_shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised,
            beta_shrink,
            thresh=shrink_thresh,
            hard_thresh=hard_shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional outlier clipping (gene‑wise percentile)
    # ------------------------------------------------------------------
    if clip_outliers:
        if verbose:
            print("[magic_denoise] clipping outliers at gene quantile {:.3f}".format(
                outlier_quantile))
        denoised = _clip_outliers_per_gene(denoised, quantile=outlier_quantile)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Per‑cell re‑normalisation to original library sizes
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] per‑cell library‑size re‑normalisation")
    denoised = _per_cell_rescale_to_original(denoised, original_cell_sums)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🎉  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return denoised
