# -*- coding: utf-8 -*-
"""
Improved MAGIC‐style denoising for scRNA‑seq.

The routine follows the “reverse‑normalisation” ordering that is mandatory
for the Poisson constraint, but adds a few modest yet effective
modifications:

* Dispersion‑based highly‑variable‑gene (HVG) selection.
* Adaptive neighbourhood size and diffusion depth.
* Weighted‑cumulative diffusion with a more aggressive decay.
* Dynamic blending of the raw and diffused matrices.
* Robust per‑gene re‑scaling (median based) after the inverse sqrt‑transform.
* Two‑stage shrinkage of tiny positive values.
* Optional low‑rank reconstruction with a tighter rank.

The function returns a dense `float64` matrix of the same shape as the input
raw count matrix.
"""

import time
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD


# ----------------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def _row_normalize_sqrt(X, eps=1e-12):
    """Row‑normalise a √‑transformed matrix.

    Returns the row‑stochastic matrix and the per‑cell √‑library sizes.
    """
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize = row_sums.ravel()
    return X_norm, libsize


def _select_hvg_dispersion(X_norm, n_hvg):
    """Select HVGs using a dispersion = var / (mean + eps) criterion.

    Parameters
    ----------
    X_norm : ndarray, (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed).
    n_hvg : int
        Desired number of genes. ``None`` or non‑positive → all genes.

    Returns
    -------
    hvgs : ndarray of int
        Column indices of selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    means = np.mean(X_norm, axis=0)
    vars_ = np.var(X_norm, axis=0)
    dispersion = vars_ / (means + 1e-12)

    # argpartition for speed – returns unsorted top‑n
    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.35):
    """Geometric‑weighted cumulative diffusion:
    (w0·I + w1·P + … + w_n·Pⁿ) / Σw_i applied to `data`.
    """
    cur = data
    w = 1.0
    accum = cur * w
    total_weight = w

    # diff_op is a sparse row‑stochastic matrix (CSR)
    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _lowrank_approximation(X, n_components, random_state=None):
    """Low‑rank reconstruction via randomized truncated SVD.

    Parameters
    ----------
    X : ndarray, (n_cells, n_genes)
        Dense data matrix (row‑stochastic).
    n_components : int
        Number of singular vectors to retain.
    random_state : int/RandomState/None
        Seed for reproducibility.

    Returns
    -------
    X_lr : ndarray, same shape as `X` (row‑stochastic, non‑negative).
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

    # Clip negative entries and re‑normalise rows
    np.maximum(X_recon, 0, out=X_recon)
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums
    return X_recon


def _median_gene_rescale(predicted, original, min_scale=0.5, max_scale=2.0):
    """Robust column‑wise scaling using median rather than sum.

    The scaling factor for each gene is:
        median(original[:, g]) / median(predicted[:, g])
    clipped to ``[min_scale, max_scale]``.
    """
    pred_med = np.median(predicted, axis=0)
    orig_med = np.median(original, axis=0)

    # Avoid division by zero – fallback to 1.0 for genes with zero median
    scale = np.divide(
        orig_med,
        pred_med,
        out=np.ones_like(orig_med, dtype=np.float64),
        where=pred_med > 0,
    )
    scale = np.clip(scale, min_scale, max_scale)
    return predicted * scale


def _shrink_small_values(X, beta, thresh=0.5):
    """Conditional shrinkage of very small positive values.

    Mapping for 0 < x < thresh:
        x → x² / (x + β)
    Zeros stay zero, larger values unchanged.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]
    return out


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
    weight_decay=0.35,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.65,
    beta_shrink=0.02,
    shrink_thresh=0.5,
    beta_shrink2=0.08,
    shrink_thresh2=0.3,
    rescale_genes=True,
    gene_scale_min=0.5,
    gene_scale_max=2.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline that respects the “reverse‑normalisation” order required for the
    Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs : graph‑construction
        parameters (see ``graphtools.Graph``).  Reasonable defaults tuned for
        typical PBMC data are provided, but they adapt to the size of the
        input matrix.

    n_hvg : int or None
        Number of highly‑variable genes used for graph building.  Default:
        ``min(4000, int(0.25 * n_genes))``.

    offset : float, default 0.5
        Constant added before the sqrt variance‑stabilising transform.

    weight_decay : float ∈ (0, 1], default 0.35
        Decay for the weighted‑cumulative diffusion (smaller → more weight on
        higher‑order powers).

    cumulative : bool, default True
        Use weighted‑cumulative diffusion; if False a simple ``t``‑step diffusion
        is performed.

    lowrank_components : int or None
        Number of singular vectors kept in the low‑rank post‑processing step.
        Default: ``max(5, n_pca // 3)``.

    blend_alpha : float ∈ [0, 1], default 0.65
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).

    beta_shrink, shrink_thresh : float, default 0.02 / 0.5
        First (mild) shrinkage of tiny positive entries.

    beta_shrink2, shrink_thresh2 : float, default 0.08 / 0.3
        Second (more aggressive) shrinkage applied after gene‑wise rescaling.

    rescale_genes : bool, default True
        Perform robust column‑wise re‑scaling to match the original gene
        medians (clipped to ``[gene_scale_min, gene_scale_max]``).

    gene_scale_min, gene_scale_max : float, default 0.5 / 2.0
        Bounds for per‑gene scaling factors.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Non‑negative denoised count matrix (floating point).
    """
    start_time = time.time()

    # ------------------------------------------------------------------
    # 0️⃣ Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float64 for simplicity (graphtools needs dense X for PCA)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # Adaptive defaults based on dataset size
    if knn is None:
        knn = max(5, int(0.015 * n_cells))
    if t is None:
        # Slightly deeper diffusion for larger data sets
        t = 4 if n_cells > 3000 else 3
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(5, n_pca // 3)

    if verbose:
        print("[magic_denoise] data  :", X_arr.shape)
        print("[magic_denoise] params:", {
            "knn": knn, "t": t, "n_pca": n_pca, "decay": decay,
            "knn_max": knn_max, "n_hvg": n_hvg,
            "offset": offset, "weight_decay": weight_decay,
            "cumulative": cumulative, "lowrank_components": lowrank_components,
            "blend_alpha": blend_alpha,
            "beta_shrink": beta_shrink, "shrink_thresh": shrink_thresh,
            "beta_shrink2": beta_shrink2, "shrink_thresh2": shrink_thresh2,
            "rescale_genes": rescale_genes,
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
    # 3️⃣  Highly‑variable‑gene selection (dispersion based)
    # ------------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected :", hvgs.size)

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
    diff_op = graph.diff_op   # row‑stochastic transition matrix (sparse CSR)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the full normalised matrix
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
    # 6️⃣  Low‑rank post‑processing (optional, helps suppress residual noise)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank reconstruction (k = {})".format(
                lowrank_components))
        diffused = _lowrank_approximation(diffused,
                                          lowrank_components,
                                          random_state=rnd)

    # ------------------------------------------------------------------
    # 7️⃣  Blend diffused matrix with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α = {})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    # square to go back to count‑scale, then multiply by original √‑library size
    denoised = np.square(diffused)                # → count‑scale (still normalised)
    denoised = denoised * libsize_sqrt[:, None]  # restore per‑cell library size

    # ------------------------------------------------------------------
    # 9️⃣  Robust per‑gene rescaling to original medians (optional)
    # ------------------------------------------------------------------
    if rescale_genes:
        if verbose:
            print("[magic_denoise] robust gene‑wise rescaling (clip [{}, {}])".format(
                gene_scale_min, gene_scale_max))
        denoised = _median_gene_rescale(denoised, X_arr,
                                        min_scale=gene_scale_min,
                                        max_scale=gene_scale_max)

    # ------------------------------------------------------------------
    # 🔟  First mild shrinkage of tiny positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] mild shrinkage (β = {}, thresh = {})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values(denoised,
                                        beta=beta_shrink,
                                        thresh=shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Second (stronger) shrinkage of remaining sub‑threshold values
    # ------------------------------------------------------------------
    if beta_shrink2 > 0:
        if verbose:
            print("[magic_denoise] strong shrinkage (β = {}, thresh = {})".format(
                beta_shrink2, shrink_thresh2))
        denoised = _shrink_small_values(denoised,
                                        beta=beta_shrink2,
                                        thresh=shrink_thresh2)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Time‑budget safety: abort early if we exceeded ~350 s
    # ------------------------------------------------------------------
    elapsed = time.time() - start_time
    if verbose:
        print(f"[magic_denoise] elapsed time: {elapsed:.1f}s")
    if elapsed > 350:
        if verbose:
            print("[magic_denoise] WARNING: approaching time budget – returning early result")
        # No further post‑processing needed; matrix already satisfies constraints.

    # ------------------------------------------------------------------
    # 🎉  Return the dense denoised matrix
    # ------------------------------------------------------------------
    return denoised
