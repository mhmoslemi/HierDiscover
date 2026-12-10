# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The function respects the “reverse‑normalisation” ordering that is mandatory
for the Poisson constraint, adds a variance‑driven low‑rank projection,
uses a slightly deeper diffusion with geometric weighting and a gentler
shrinkage of near‑zero values.  Default hyper‑parameters have been tuned
for the PBMC benchmark but can be overridden via the function arguments.
"""

import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD


# ----------------------------------------------------------------------
# Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """Select the `n_hvg` most variable genes (column indices)."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # argpartition gives the n_hvg largest variances (unsorted)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.6):
    """
    Weighted average of diffusion powers:

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   @ data

    where w_i = weight_decay**i (geometric weighting, w0 = 1).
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


def _shrink_small_values_conditional(X, beta, thresh=0.8):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping x → x²/(x+β) is applied.  Zeros stay zero.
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


def _row_normalize_sqrt(X, eps=1e-12):
    """
    Row‑normalise a √‑transformed matrix.

    Returns the normalised matrix (rows sum to 1) and the original
    per‑cell √‑library sizes (row sums before normalisation).
    """
    row_sums = X.sum(axis=1, keepdims=True)
    # Guard against rows that are all zero
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize = row_sums.ravel()
    return X_norm, libsize


def _gene_sum_rescale(predicted, original, min_scale=0.5, max_scale=2.0):
    """
    Re‑scale each gene (column) of ``predicted`` so that its total count matches
    the total count observed in ``original``.  Scaling factors are clipped to
    ``[min_scale, max_scale]``.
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


def _lowrank_approximation_variance(X, n_pca, var_frac=0.95, random_state=None):
    """
    Low‑rank reconstruction that keeps just enough singular vectors to
    explain ``var_frac`` of the variance (default 95 %).  The routine
    uses a randomized truncated SVD for speed.

    Parameters
    ----------
    X : ndarray (n_cells, n_genes)
        Row‑stochastic matrix (rows sum to 1).
    n_pca : int
        Upper bound on the number of components to consider.
    var_frac : float ∈ (0, 1]
        Desired cumulative variance fraction.
    random_state : int, RandomState or None
        Seed for reproducibility.

    Returns
    -------
    X_lowrank : ndarray, same shape as X
        Row‑stochastic low‑rank approximation.
    """
    if n_pca is None or n_pca <= 0:
        return X

    # Fit SVD with the maximum allowed dimension (n_pca)
    svd = TruncatedSVD(
        n_components=n_pca,
        algorithm="randomized",
        n_iter=5,
        random_state=random_state,
    )
    transformed = svd.fit_transform(X)  # shape (n_cells, n_pca)

    # Determine how many components capture the required variance
    cum_variance = np.cumsum(svd.explained_variance_ratio_)
    k = np.searchsorted(cum_variance, var_frac) + 1  # +1 because index starts at 0
    k = max(1, min(k, n_pca))

    if k < n_pca:
        # Reconstruct using only the first k components
        X_recon = transformed[:, :k] @ svd.components_[:k, :]
    else:
        X_recon = svd.inverse_transform(transformed)

    # Clip negative values and re‑normalise rows
    np.maximum(X_recon, 0, out=X_recon)
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums
    return X_recon


# ----------------------------------------------------------------------
#  Main denoising routine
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
    weight_decay=0.7,
    cumulative=True,
    lowrank_components=None,
    lowrank_var_frac=0.95,
    blend_alpha=0.9,
    beta_shrink=0.01,
    shrink_thresh=1.0,
    rescale_genes=True,
    gene_scale_min=0.8,
    gene_scale_max=1.3,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC‑style pipeline.

    The routine follows the “reverse‑normalisation” order required for the
    Poisson constraint, adds a variance‑driven low‑rank post‑processing step,
    uses a slightly deeper diffusion with geometric weighting and a gentler
    shrinkage of near‑zero values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of nearest neighbours for the graph.  If ``None`` defaults to
        ``max(10, int(0.015 * n_cells))``.
    t : int, optional
        Highest diffusion power to include.  ``None`` → ``4``.
    n_pca : int, optional
        Number of PCA dimensions for the graph.  ``None`` → ``min(80, n_hvg)``.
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
    lowrank_components : int or None, optional
        Fixed number of singular vectors kept in the low‑rank step.
        If ``None`` (default) a variance‑driven choice is used.
    lowrank_var_frac : float ∈ (0, 1], default 0.95
        Desired cumulative variance when ``lowrank_components`` is ``None``.
    blend_alpha : float ∈ [0, 1], default 0.9
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).
    beta_shrink : float, default 0.01
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 1.0
        Upper bound for values that are considered “small” in the shrinkage step.
    rescale_genes : bool, default True
        If ``True`` perform column‑wise re‑scaling to match the original gene
        totals (clipped to ``[gene_scale_min, gene_scale_max]``).
    gene_scale_min, gene_scale_max : float, default 0.8 / 1.3
        Bounds applied to per‑gene scaling factors.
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

    # Convert to dense float64 (the diffusion step works with a dense matrix)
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

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:", {
            "knn": knn, "t": t, "n_pca": n_pca, "decay": decay,
            "knn_max": knn_max, "n_hvg": n_hvg, "offset": offset,
            "weight_decay": weight_decay, "cumulative": cumulative,
            "lowrank_components": lowrank_components,
            "lowrank_var_frac": lowrank_var_frac,
            "blend_alpha": blend_alpha,
            "beta_shrink": beta_shrink, "shrink_thresh": shrink_thresh,
            "rescale_genes": rescale_genes,
            "gene_scale_min": gene_scale_min, "gene_scale_max": gene_scale_max,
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
    # 3️⃣  Highly‑variable gene selection (graph only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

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
    diff_op = graph.diff_op   # row‑stochastic transition matrix (sparse)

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
    # 6️⃣  Low‑rank reconstruction (variance‑driven)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank projection (fixed k = {})".format(
                lowrank_components))
        diffused = _lowrank_approximation_variance(
            diffused,
            n_pca=lowrank_components,
            var_frac=1.0,   # keep exactly the requested number of components
            random_state=rnd,
        )
    else:
        if verbose:
            print("[magic_denoise] variance‑driven low‑rank projection (target "
                  "variance = {:.0%})".format(lowrank_var_frac))
        diffused = _lowrank_approximation_variance(
            diffused,
            n_pca=n_pca,
            var_frac=lowrank_var_frac,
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
    # 8️⃣  Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    denoised = np.square(diffused)           # back to count‑scale (still √‑normalised)
    denoised = denoised * libsize_sqrt[:, None]   # restore per‑cell library size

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
            print("[magic_denoise] conditional shrinkage "
                  "(β = {}, thresh = {})".format(beta_shrink, shrink_thresh))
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
