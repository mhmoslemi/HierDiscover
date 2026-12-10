# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The routine follows the “reverse‑normalisation” order that is required
for the Poisson‐norm constraint, but fixes the inverse square‑root
transform, adds a small per‑cell sanity check and keeps the optional
low‑rank / blending / shrinkage steps from the original implementation.
All helper functions are top‑level (no closures) and only the allowed
libraries are used.
"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import warnings

# ----------------------------------------------------------------------
# Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm: np.ndarray, n_hvg: int | None) -> np.ndarray:
    """
    Select the most variable genes from a row‑normalised matrix.

    Parameters
    ----------
    X_norm : ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep.  ``None`` or a non‑positive value returns all.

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


def _weighted_cumulative_diffuse(
    data: np.ndarray,
    diff_op,
    n_iter: int,
    weight_decay: float = 0.6,
) -> np.ndarray:
    """
    Weighted average of diffusion powers:

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i  @ data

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
    thresh : float, optional (default = 0.8)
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
        n_iter=5,
        random_state=random_state,
    )
    transformed = svd.fit_transform(X)
    X_recon = svd.inverse_transform(transformed)

    # Clip negative values – they cannot be interpreted as expression
    np.maximum(X_recon, 0, out=X_recon)

    # Row‑normalise again (row‑stochastic)
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _row_normalize_sqrt(
    X: np.ndarray,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Row‑normalise a √‑transformed matrix.

    Returns the normalised matrix (rows sum to 1) and the original
    per‑cell √‑library sizes (row sums before normalisation).

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        √‑transformed matrix.
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    X_norm : ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix.
    libsize_sqrt : ndarray, shape (n_cells,)
        Row sums of the original √‑matrix.
    """
    row_sums = X.sum(axis=1, keepdims=True)
    # Guard against rows that are all zero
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

    # Compute safe division, avoid divide‑by‑zero
    scale = np.divide(
        orig_sums,
        pred_sums,
        out=np.ones_like(orig_sums, dtype=np.float64),
        where=pred_sums > 0,
    )
    scale = np.clip(scale, min_scale, max_scale)

    # Broadcast multiplication over columns
    return predicted * scale


# ----------------------------------------------------------------------
# Main denoising routine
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
    weight_decay: float = 0.5,
    cumulative: bool = True,
    lowrank_components: int | None = None,
    blend_alpha: float = 0.8,
    beta_shrink: float = 0.03,
    shrink_thresh: float = 0.8,
    rescale_genes: bool = True,
    gene_scale_min: float = 0.5,
    gene_scale_max: float = 2.0,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style pipeline.

    The function respects the “reverse‑normalisation” ordering that is required
    for the Poisson constraint, fixes the inverse square‑root transform, and
    retains the fast weighted‑cumulative diffusion, low‑rank projection,
    gene‑wise rescaling and conditional shrinkage steps introduced in the
    reference implementation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).  Must be non‑negative.
    knn, t, n_pca, decay, knn_max, n_hvg, lowrank_components : int / float, optional
        Graph‑building and low‑rank hyper‑parameters.  Reasonable defaults tuned
        for the PBMC benchmark are provided when ``None``.
    random_state : int, optional
        Seed for reproducibility of stochastic parts (e.g. SVD).
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    offset : float, default 0.5
        Constant added before the square‑root variance‑stabilising transform.
    weight_decay : float ∈ (0, 1], default 0.5
        Geometric decay factor for the weighted‑cumulative diffusion.
    cumulative : bool, default True
        Use weighted‑cumulative diffusion when ``True``; otherwise a single
        diffusion of exactly ``t`` steps.
    blend_alpha : float ∈ [0, 1], default 0.8
        Weight of the diffused matrix when blending with the raw stochastic
        matrix (``α·diffused + (1‑α)·raw``).
    beta_shrink, shrink_thresh : float, optional
        Parameters of the conditional shrinkage of very small positive values.
    rescale_genes : bool, default True
        Perform column‑wise re‑scaling to match the original gene totals
        (clipped to ``[gene_scale_min, gene_scale_max]``).
    gene_scale_min, gene_scale_max : float, optional
        Bounds applied to per‑gene scaling factors.
    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix, ready for the evaluation
        functions defined in the competition description.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float64 array – required for the diffusion step.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if np.any(X_arr < 0):
        raise ValueError("Input count matrix must be non‑negative.")
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # Hyper‑parameter defaults (tuned for PBMC)
    # ------------------------------------------------------------------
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
        print("[magic_denoise] Input shape:", X_arr.shape)
        print("[magic_denoise] Hyper‑params:", {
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
            "blend_alpha": blend_alpha,
            "beta_shrink": beta_shrink,
            "shrink_thresh": shrink_thresh,
            "rescale_genes": rescale_genes,
            "gene_scale_min": gene_scale_min,
            "gene_scale_max": gene_scale_max,
        })

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (VST)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset)  # shape (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (row‑stochastic)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable gene selection (graph construction only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix (P)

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
    # 7️⃣  Blend with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] Blending diffused with raw (α = {})".format(
                blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform – **correct** reconstruction
    # ------------------------------------------------------------------
    # Multiply by original √‑library size BEFORE squaring, then subtract the
    # offset that was added prior to the VST.
    Y = diffused * libsize_sqrt[:, None]          # back to √‑space
    denoised = np.square(Y) - offset              # obtain count scale
    # Numerical safety – any tiny negatives become zero
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 9️⃣  Optional gene‑wise re‑balancing to the original totals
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
    # 🔟  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Conditional shrinkage (β = {}, thresh = {})"
                  .format(beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised,
            beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Final sanity – ensure non‑negativity & type
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)
    denoised = denoised.astype(np.float64, copy=False)

    # ------------------------------------------------------------------
    # 🎉  Return the denoised matrix (same shape as the input)
    # ------------------------------------------------------------------
    return denoised
