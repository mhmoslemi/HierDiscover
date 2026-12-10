# -*- coding: utf-8 -*-
"""
MAGIC‑plus – an enhanced diffusion‑based denoiser for scRNA‑seq counts.

The implementation follows the “reverse‑normalisation” order that is
required to satisfy the Poisson hard‑constraint, and adds a
gene‑wise adaptive blending step, a slightly stronger conditional shrinkage
and a few convenience knobs.  All helper functions are defined at the
module level (no closures) and only the allowed libraries are used.
"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from typing import Optional, Tuple

# ----------------------------------------------------------------------
# Helper utilities (top level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm: np.ndarray, n_hvg: Optional[int]) -> np.ndarray:
    """
    Return column indices of the n_hvg most variable genes.

    Parameters
    ----------
    X_norm : ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep. ``None``/non‑positive returns all genes.

    Returns
    -------
    hvgs : ndarray of int, shape (n_selected,)
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # unsorted top‑n variances
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(
    data: np.ndarray,
    diff_op: np.ndarray,
    n_iter: int,
    weight_decay: float = 0.6,
) -> np.ndarray:
    """
    Compute a weighted sum of successive diffusion powers:

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i  @ data ,

    where w_i = weight_decay**i (geometric weighting, w0 = 1).

    Parameters
    ----------
    data : ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix to be diffused.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float ∈ (0, 1]
        Decay factor; larger values give more weight to higher‑order terms.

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
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Low‑rank reconstruction of a row‑stochastic matrix via randomized SVD.

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (rows sum to 1).
    n_components : int
        Number of singular vectors to retain.
    random_state : int or None, optional
        Seed for reproducibility.

    Returns
    -------
    X_lowrank : ndarray, shape (n_cells, n_genes)
        Re‑constructed matrix with rows re‑normalised.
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

    # Clip negatives (cannot be counts) and renormalise rows
    np.maximum(X_recon, 0, out=X_recon)
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums
    return X_recon


def _shrink_small_values_conditional(
    X: np.ndarray, beta: float, thresh: float = 0.8
) -> np.ndarray:
    """
    Shrink very small positive entries while leaving larger ones untouched.

    Mapping for 0 < x < thresh:
        x → x² / (x + β) .

    Zeros stay zero.

    Parameters
    ----------
    X : ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 0.8)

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


def _row_normalize_sqrt(
    X: np.ndarray, eps: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Row‑normalise a √‑transformed matrix.

    Returns
    -------
    X_norm : ndarray, rows sum to 1
    libsize : ndarray, original row sums (√‑library sizes)
    """
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize = row_sums.ravel()
    return X_norm, libsize


def _gene_sum_rescale(
    predicted: np.ndarray,
    original: np.ndarray,
    min_scale: float = 0.5,
    max_scale: float = 2.0,
) -> np.ndarray:
    """
    Column‑wise rescale ``predicted`` so that each gene’s total matches the
    original counts, with optional clipping of the scaling factors.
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


def _gene_variance_blend(
    diffused: np.ndarray,
    raw_norm: np.ndarray,
    gene_variance: np.ndarray,
    gamma: float,
    min_alpha: float = 0.2,
    max_alpha: float = 0.95,
) -> np.ndarray:
    """
    Perform per‑gene blending between the diffused matrix and the raw
    normalised matrix.  The blending weight for gene g is

        α_g = var_g / (var_g + γ)

    clipped to ``[min_alpha, max_alpha]``.  This lets highly variable
    genes be smoothed more aggressively while preserving the signal of
    stable genes.

    Parameters
    ----------
    diffused : ndarray, shape (n_cells, n_genes)
        Diffused (row‑stochastic) matrix.
    raw_norm : ndarray, shape (n_cells, n_genes)
        Original row‑stochastic matrix (before diffusion).
    gene_variance : ndarray, shape (n_genes,)
        Variance of each gene across cells (computed on ``raw_norm``).
    gamma : float > 0
        Smoothing constant that controls the overall strength of the blend.
    min_alpha, max_alpha : float
        Bounds for the per‑gene blending coefficient.

    Returns
    -------
    blended : ndarray, shape (n_cells, n_genes)
    """
    # Compute α_g = var / (var + γ) and clip
    alpha = gene_variance / (gene_variance + gamma)
    alpha = np.clip(alpha, min_alpha, max_alpha)

    # Broadcast α over rows
    return diffused * alpha + raw_norm * (1.0 - alpha)


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: Optional[int] = None,
    t: Optional[int] = None,
    n_pca: Optional[int] = None,
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    n_hvg: Optional[int] = None,
    offset: float = 0.5,
    weight_decay: float = 0.5,
    cumulative: bool = True,
    lowrank_components: Optional[int] = None,
    # NEW PARAMETERS
    gene_blend_gamma: float = 0.1,
    gene_blend_alpha_min: float = 0.2,
    gene_blend_alpha_max: float = 0.95,
    # END NEW
    blend_alpha: float = 0.8,
    beta_shrink: float = 0.04,
    shrink_thresh: float = 0.8,
    rescale_genes: bool = True,
    gene_scale_min: float = 0.5,
    gene_scale_max: float = 2.0,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The function respects the “reverse‑normalisation” order that is mandatory
    for the Poisson hard‑constraint, adds a per‑gene adaptive blending step,
    and retains the original set of tunable hyper‑parameters.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, n_hvg : int / float, optional
        Graph‑construction hyper‑parameters (default values tuned for PBMC).

    offset : float, default 0.5
        Constant added before the √‑variance‑stabilising transform.

    weight_decay : float ∈ (0, 1], default 0.5
        Geometric decay for weighted‑cumulative diffusion.

    cumulative : bool, default True
        Use weighted‑cumulative diffusion when True, otherwise a single P^t step.

    lowrank_components : int or None, optional
        Number of singular vectors kept in the low‑rank post‑processing step.
        ``None`` → ``n_pca // 2``.

    **Gene‑wise adaptive blending (new)**

    gene_blend_gamma : float > 0, default 0.1
        Controls the strength of per‑gene blending; larger → stronger
        reliance on the diffused matrix for high‑variance genes.

    gene_blend_alpha_min / gene_blend_alpha_max : float ∈ [0, 1]
        Bounds for the per‑gene blending coefficient α_g.

    blend_alpha : float ∈ [0, 1], default 0.8
        Global blending weight (α·diffused + (1‑α)·raw).  Kept for backward
        compatibility; if set to 1.0 the global blend is disabled.

    beta_shrink, shrink_thresh : float, optional
        Parameters of the conditional shrinkage of very small positive values.

    rescale_genes, gene_scale_min, gene_scale_max : bool / float, optional
        Column‑wise re‑scaling to match original gene totals (clipped to the
        supplied interval).

    random_state, n_jobs, verbose : optional
        Random seed, parallelism and logging.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix, on the original count
        scale (no log‑transformation applied).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert input to dense float64
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # Default hyper‑parameters (tuned on PBMC)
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
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:", {
            "knn": knn,
            "t": t,
            "n_pca": n_pca,
            "decay": decay,
            "knn_max": knn_max,
            "n_hvg": n_hvg,
            "offset": offset,
            "weight_decay": weight_decay,
            "cumulative": cumulative,
            "lowrank_components": lowrank_components,
            "gene_blend_gamma": gene_blend_gamma,
            "gene_blend_alpha_min": gene_blend_alpha_min,
            "gene_blend_alpha_max": gene_blend_alpha_max,
            "blend_alpha": blend_alpha,
            "beta_shrink": beta_shrink,
            "shrink_thresh": shrink_thresh,
            "rescale_genes": rescale_genes,
            "gene_scale_min": gene_scale_min,
            "gene_scale_max": gene_scale_max,
        })

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Freeman‑Tukey style)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset)           # sqrt(x + offset)

    # ------------------------------------------------------------------
    # 2️⃣  Row‑normalise in √‑space (makes rows sum to 1 → stochastic)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection for graph construction only
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)
    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (graphtools) – uses PCA internally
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
    diff_op = graph.diff_op                    # row‑stochastic transition matrix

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
    # 6️⃣  Low‑rank projection (optional, helps reduce residual noise)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank projection (k = {})".format(
                lowrank_components))
        diffused = _lowrank_approximation(
            diffused, lowrank_components, random_state=rnd
        )

    # ------------------------------------------------------------------
    # 7️⃣  Global blending (raw vs diffused) – same as original
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] global blending (α = {})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  **Gene‑wise adaptive blending** (new step)
    # ------------------------------------------------------------------
    if gene_blend_gamma > 0:
        # Gene variance is computed on the raw normalised matrix
        gene_var = np.var(X_norm, axis=0)
        if verbose:
            print("[magic_denoise] gene‑wise adaptive blending (γ = {}, α∈[{},{})".format(
                gene_blend_gamma, gene_blend_alpha_min, gene_blend_alpha_max))
        diffused = _gene_variance_blend(
            diffused,
            X_norm,
            gene_variance=gene_var,
            gamma=gene_blend_gamma,
            min_alpha=gene_blend_alpha_min,
            max_alpha=gene_blend_alpha_max,
        )

    # ------------------------------------------------------------------
    # 9️⃣  Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    # (√‑space)² → count‑scale, then multiply by original √‑library size.
    denoised = np.square(diffused)                     # back to count scale
    denoised = denoised * libsize_sqrt[:, None]       # restore per‑cell size

    # ------------------------------------------------------------------
    # 🔟  Optional column‑wise rescaling to original gene totals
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
    # 1️⃣1️⃣  Conditional shrinkage of very small positive entries
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage "
                  "(β = {}, thresh = {})".format(beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🎉  Return dense denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return denoised
