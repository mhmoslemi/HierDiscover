# -*- coding: utf-8 -*-
"""
Enhanced MAGIC‑style denoiser for scRNA‑seq count matrices.

The algorithm incorporates an Anscombe variance‑stabilising transform,
a weighted‑cumulative diffusion with a slightly larger decay, a higher‑dimensional
PCA for graph construction, and a stronger conditional shrinkage of tiny
values.  All steps respect the “reverse‑normalisation” ordering that is
necessary for the Poisson constraint.

The implementation uses only numpy, scprep, graphtools, sklearn and scipy
and follows the required “no‑closures” rule.
"""

import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD


# ----------------------------------------------------------------------
# Helper functions (must stay at module level)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """Select the most variable genes (by plain variance) from a row‑normalised matrix."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.7):
    """
    Compute a weighted cumulative diffusion:

        (I·w0 + P·w1 + … + Pⁿ·w_n) / Σw_i   @ data

    where w_i = weight_decay ** i (w0 = 1).  ``data`` must be row‑stochastic,
    ``diff_op`` a row‑stochastic transition matrix.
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


def _shrink_small_values_conditional(X, beta, thresh=0.7):
    """
    Shrink very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping x → x²/(x+β) is applied.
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


def _lowrank_approximation(X, n_components, random_state=None):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using randomized SVD.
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

    # Clip negatives and re‑normalise rows
    np.maximum(X_recon, 0, out=X_recon)
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _gene_sum_rescale(predicted, original, min_scale=0.5, max_scale=2.0):
    """Column‑wise rescale ``predicted`` so that each gene’s total matches the original."""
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


def _anscombe_transform(X):
    """Anscombe variance‑stabilising transform: 2·√(x+3/8)."""
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _inv_anscombe_transform(Y):
    """Inverse of the Anscombe transform."""
    return (Y / 2.0) ** 2 - 3.0 / 8.0


def _row_normalize_general(X):
    """Row‑normalise a (non‑negative) matrix to make rows sum to 1."""
    row_sums = X.sum(axis=1, keepdims=True)
    # Guard against division by zero
    row_sums[row_sums == 0] = 1.0
    X_norm = X / row_sums
    libsize = row_sums.ravel()          # the original row sums (library sizes in transformed space)
    return X_norm, libsize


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
    weight_decay=0.7,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.9,
    beta_shrink=0.04,
    shrink_thresh=0.7,
    rescale_genes=True,
    gene_scale_min=0.5,
    gene_scale_max=2.0,
    use_anscombe=True,
    offset=0.5,                         # kept for backward compatibility – ignored when use_anscombe=True
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.

    The routine follows the “reverse‑normalisation” order that is required for
    the Poisson loss constraint, but uses the Anscombe transform (instead of a
    plain square‑root) for superior variance stabilisation.  Diffusion is
    performed with a weighted‑cumulative scheme (default `t=4`,
    `weight_decay=0.7`).  After diffusion the data are rescaled back to the
    original library size, optionally re‑balanced gene‑wise, and finally a
    conditional shrinkage of tiny values is applied.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of neighbours for the graph.  Default ``max(10, int(0.015 * n_cells))``.
    t : int, optional
        Highest diffusion power to include.  Default ``4``.
    n_pca : int, optional
        Number of PC dimensions for the graph.  Default ``min(120, n_hvg)``.
    decay : float, optional
        Gaussian kernel decay for ``graphtools``.  Default ``0.4``.
    knn_max : int, optional
        Upper bound on neighbours examined during graph building.
        Default ``knn * 5``.
    random_state : int or None, optional
        Seed for reproducibility.
    n_jobs : int, default ``2``
        Number of CPU cores for ``graphtools``.
    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        Default ``min(4000, int(0.25 * n_genes))``.
    weight_decay : float ∈ (0, 1], default ``0.7``
        Geometric decay factor for the weighted‑cumulative diffusion.
    cumulative : bool, default ``True``
        Use weighted‑cumulative diffusion when ``True``.
    lowrank_components : int or None, optional
        Number of singular vectors kept after diffusion.
        Default ``max(1, n_pca // 2)``.
    blend_alpha : float ∈ [0, 1], default ``0.9``
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).
    beta_shrink : float, default ``0.04``
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default ``0.7``
        Upper bound for values considered “small” in the shrinkage step.
    rescale_genes : bool, default ``True``
        Perform column‑wise re‑scaling to match the original gene totals
        (clipped to ``[gene_scale_min, gene_scale_max]``).
    gene_scale_min, gene_scale_max : float, default ``0.5`` / ``2.0``
        Bounds applied to per‑gene scaling factors.
    use_anscombe : bool, default ``True``
        Apply the Anscombe transform (recommended) instead of the plain
        square‑root transform.
    offset : float, default ``0.5``
        Constant added before the square‑root transform – ignored when
        ``use_anscombe=True`` (kept for API compatibility).
    verbose : bool, default ``False``
        Print progress information.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Ensure a dense NumPy array (float64) – scprep handles sparse input nicely
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ---- default hyper‑parameters tuned for PBMC --------------------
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
        # give the graph a little extra expressive power
        n_pca = min(120, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(1, n_pca // 2)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:", {
            "knn": knn, "t": t, "n_pca": n_pca, "decay": decay,
            "knn_max": knn_max, "n_hvg": n_hvg,
            "weight_decay": weight_decay, "cumulative": cumulative,
            "lowrank_components": lowrank_components, "blend_alpha": blend_alpha,
            "beta_shrink": beta_shrink, "shrink_thresh": shrink_thresh,
            "rescale_genes": rescale_genes, "gene_scale_min": gene_scale_min,
            "gene_scale_max": gene_scale_max, "use_anscombe": use_anscombe,
        })

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (Anscombe or sqrt)
    # ------------------------------------------------------------------
    if use_anscombe:
        X_trans = _anscombe_transform(X_arr)
    else:
        X_trans = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣  Row‑normalise in transformed space (row‑stochastic matrix)
    # ------------------------------------------------------------------
    X_norm, libsize_trans = _row_normalize_general(X_trans)

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable gene selection (graph construction only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph with graphtools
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
    diff_op = graph.diff_op                     # row‑stochastic transition matrix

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
    # 6️⃣  Optional low‑rank reconstruction (helps suppress residual noise)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank projection (k={})".format(
                lowrank_components))
        diffused = _lowrank_approximation(diffused, lowrank_components,
                                          random_state=rnd)

    # ------------------------------------------------------------------
    # 7️⃣  Blend diffused matrix with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α={})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Inverse transform back to the original count scale
    # ------------------------------------------------------------------
    # Undo the row‑normalisation by re‑multiplying with the original library sizes
    denoised = diffused * libsize_trans[:, None]

    # Inverse variance‑stabilising transform
    if use_anscombe:
        denoised = _inv_anscombe_transform(denoised)
    else:
        denoised = np.square(denoised)

    # Numerical safety – clip negatives that may appear after the inverse transform
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 9️⃣  Optional gene‑wise re‑balancing to the original totals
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
            print("[magic_denoise] conditional shrinkage (β={}, thresh={})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Final safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🎉  Return the denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return denoised
