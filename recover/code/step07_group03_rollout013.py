# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising routine for scRNA‑seq counts.

The algorithm follows the “reverse‑normalisation” ordering that is
mandatory for the Poisson constraint, and adds a few lightweight
optimisations:
  * dispersion‑based HVG selection,
  * subtraction of the VST offset after diffusion,
  * per‑cell library‑size re‑scaling before the optional gene‑wise
    rescaling,
  * a slightly more conservative blending of raw and diffused
    matrices.

All helper functions are defined at top‑level as required by the
challenge rules.
"""

import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD


# ----------------------------------------------------------------------
# Helper functions (top‑level)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg):
    """
    Select the most variable genes using a simple dispersion metric.

    Parameters
    ----------
    X_norm : ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (√‑transformed, library‑size normalised).
    n_hvg : int or None
        Number of highly‑variable genes to retain. ``None`` or non‑positive
        returns all genes.

    Returns
    -------
    hvgs : ndarray of int, shape (n_selected,)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # mean expression per gene (across cells)
    mean = np.mean(X_norm, axis=0)
    var = np.var(X_norm, axis=0)

    # Avoid division by zero for completely silent genes
    mean_safe = np.where(mean == 0, 1e-12, mean)

    # Dispersion = variance / mean^{0.5}  (heuristic that works well for
    # √‑transformed data)
    dispersion = var / np.sqrt(mean_safe)

    # Choose the genes with highest dispersion
    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs


def _row_normalize_sqrt(X, eps=1e-12):
    """
    Row‑normalise a √‑transformed matrix.

    Returns the normalised matrix (rows sum to 1) together with the
    original √‑library sizes (row sums before normalisation).

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        √‑transformed, non‑negative matrix.
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    X_norm : ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix.
    libsize : ndarray, shape (n_cells,)
        Original √‑library size per cell (row sums of ``X``).
    """
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize = row_sums.ravel()
    return X_norm, libsize


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.6):
    """
    Weighted cumulative diffusion:

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i  @ data

    with geometric weights w_i = weight_decay**i (w0 = 1).

    Parameters
    ----------
    data : ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix to be diffused.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int
        Highest diffusion power to include.
    weight_decay : float ∈ (0, 1]
        Geometric decay factor.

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
        Row‑stochastic matrix.
    n_components : int
        Number of singular vectors to retain.
    random_state : int, RandomState or None

    Returns
    -------
    X_lowrank : ndarray, shape (n_cells, n_genes)
        Re‑constructed matrix, rows re‑normalised to sum to 1.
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
        n_iter=5,
        random_state=random_state,
    )
    transformed = svd.fit_transform(X)
    X_recon = svd.inverse_transform(transformed)

    np.maximum(X_recon, 0, out=X_recon)

    # Re‑normalise rows to be stochastic
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _shrink_small_values_conditional(X, beta, thresh=0.8):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping x → x²/(x+β) is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 0.8)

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
    Column‑wise re‑scaling so that each gene’s total matches the original
    raw counts, with clipping to avoid extreme amplification.

    Parameters
    ----------
    predicted : ndarray, shape (n_cells, n_genes)
        Denoised counts.
    original : ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    min_scale, max_scale : float
        Bounds for per‑gene scaling factors.

    Returns
    -------
    scaled : ndarray, shape (n_cells, n_genes)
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


def _per_cell_rescale_to_original(denoised, original_counts, eps=1e-12):
    """
    Rescale each cell so that its library size matches the original
    raw library size.

    Parameters
    ----------
    denoised : ndarray, shape (n_cells, n_genes)
        Matrix after inverse √‑transform (still may be biased).
    original_counts : ndarray, shape (n_cells, n_genes)
        Raw integer count matrix.
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    rescaled : ndarray, same shape as ``denoised``.
    """
    cell_sum_denoised = denoised.sum(axis=1)
    cell_sum_original = original_counts.sum(axis=1)

    # Protect against zero rows (should not happen, but be safe)
    cell_sum_denoised = np.where(cell_sum_denoised < eps, eps, cell_sum_denoised)

    scale = cell_sum_original / cell_sum_denoised
    return denoised * scale[:, None]


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    offset=0.5,
    weight_decay=0.5,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.85,
    beta_shrink=0.03,
    shrink_thresh=0.8,
    rescale_genes=True,
    gene_scale_min=0.5,
    gene_scale_max=2.0,
    per_cell_rescale=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The implementation respects the reverse‑normalisation order required
    for the Poisson constraint, adds dispersion‑based HVG selection,
    subtracts the VST offset after diffusion, and optionally rescales each
    cell to its original library size before a gene‑wise re‑balancing step.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, n_hvg, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (defaults tuned for
        PBMC).  All can be overridden via ``kwargs``.

    offset : float, default 0.5
        Constant added before the square‑root variance stabilisation.

    weight_decay : float ∈ (0, 1], default 0.5
        Geometric decay factor for weighted‑cumulative diffusion.

    cumulative : bool, default True
        Use weighted‑cumulative diffusion when ``True``; otherwise a plain
        diffusion of exactly ``t`` steps.

    lowrank_components : int or None, default ``n_pca // 2``
        Number of singular vectors kept in the low‑rank post‑processing
        step.

    blend_alpha : float ∈ [0, 1], default 0.85
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).

    beta_shrink, shrink_thresh :
        Parameters for the conditional small‑value shrinkage (see
        ``_shrink_small_values_conditional``).

    rescale_genes : bool, default True
        Whether to perform column‑wise re‑scaling to match the original
        gene totals (clipped to ``[gene_scale_min, gene_scale_max]``).

    gene_scale_min, gene_scale_max : float, default 0.5 / 2.0
        Bounds applied to per‑gene scaling factors.

    per_cell_rescale : bool, default True
        If ``True`` rescale each cell to its original library size after
        the inverse √‑transform (helps the downstream log‑normalisation).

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

    # Convert to dense numpy array (float64)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # Hyper‑parameter defaults (PBMC‑tuned)
    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 3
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
        print("[magic_denoise] Data shape:", X_arr.shape)
        print("[magic_denoise] Hyper‑parameters:", {
            "knn": knn, "t": t, "n_pca": n_pca, "decay": decay,
            "knn_max": knn_max, "n_hvg": n_hvg, "offset": offset,
            "weight_decay": weight_decay, "cumulative": cumulative,
            "lowrank_components": lowrank_components, "blend_alpha": blend_alpha,
            "beta_shrink": beta_shrink, "shrink_thresh": shrink_thresh,
            "rescale_genes": rescale_genes, "gene_scale_min": gene_scale_min,
            "gene_scale_max": gene_scale_max, "per_cell_rescale": per_cell_rescale,
        })

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (row‑stochastic)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable gene selection (graph construction only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] Selected HVGs:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph with graphtools
    # ------------------------------------------------------------------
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
    # 6️⃣  Low‑rank reconstruction (optional)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] Low‑rank projection (k = {})".format(
                lowrank_components))
        diffused = _lowrank_approximation(
            diffused, lowrank_components, random_state=rnd
        )

    # ------------------------------------------------------------------
    # 7️⃣  Blend with the raw normalised matrix to avoid over‑smoothing
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] Blending (α = {})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform (remove the offset added before sqrt)
    # ------------------------------------------------------------------
    # (diffused · libsize_sqrt)²  =  X + offset  →  subtract offset
    denoised = np.square(diffused) * libsize_sqrt[:, None] - offset
    # Numerical safety
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 9️⃣  Optional per‑cell library‑size re‑scaling (helps MSE)
    # ------------------------------------------------------------------
    if per_cell_rescale:
        if verbose:
            print("[magic_denoise] Per‑cell library re‑scaling to original totals")
        denoised = _per_cell_rescale_to_original(denoised, X_arr)

    # ------------------------------------------------------------------
    # 🔟  Optional gene‑wise re‑balancing to the original totals
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Conditional shrinkage (β = {}, thresh = {})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised,
            beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Final non‑negativity enforcement
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🎉  Return dense ndarray matching the input shape
    # ------------------------------------------------------------------
    return denoised
