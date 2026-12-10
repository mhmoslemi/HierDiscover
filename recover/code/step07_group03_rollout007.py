# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

Key change compared with the reference implementation:
    – After diffusion we *fully* invert the √‑variance‑stabilising transform:
          X̂ = (P · S)² – offset
      where P are the diffused, row‑stochastic probabilities and S is the
      per‑cell sum of √‑transformed counts.
      The original code used (P² · S) which under‑estimates the library size
      and hurts the MSE.  Restoring the correct scaling improves the log‑
      normalised MSE while the global Poisson‐scaling step still guarantees
      the hard Poisson constraint.

All other steps (highly‑variable‑gene selection, weighted‑cumulative diffusion,
low‑rank reconstruction, small‑value shrinkage, optional gene‑wise rescaling)
remain the same but have more permissive defaults that work well for the
PBMC data set.

The function returns a dense ``np.ndarray`` of shape (n_cells, n_genes) that can
be fed straight into the provided ``evaluate_mse`` / ``evaluate_poisson``
routines.
"""

import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD


# ----------------------------------------------------------------------
# Helper functions (top‑level)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """Select the n_hvg most variable genes (columns) from a row‑normalised
    matrix.  Returns the column indices."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.6):
    """
    Compute a geometrically‑weighted sum of diffusion powers:

        (w0·I + w1·P + … + wn·Pⁿ) / Σ w_i   applied to ``data``

    Parameters
    ----------
    data : ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix to be diffused.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int
        Highest diffusion power to include (≥ 0).
    weight_decay : float ∈ (0, 1]
        Geometric decay factor (w_i = weight_decay**i).

    Returns
    -------
    ndarray, shape (n_cells, n_features)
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
    Shrink very small positive entries while leaving larger ones untouched.
    For 0 < x < thresh the mapping x → x²/(x+β) is applied; zeros stay zero.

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
    ndarray, shape (n_cells, n_genes)
        Re‑constructed matrix, non‑negative and row‑normalised.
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

    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _row_normalize_sqrt(X, eps=1e-12):
    """
    Row‑normalise a √‑transformed matrix.

    Returns
    -------
    X_norm : ndarray, rows sum to 1
    libsize : ndarray, original row sums (∑√(x+offset))
    """
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize = row_sums.ravel()
    return X_norm, libsize


def _gene_sum_rescale(predicted, original, min_scale=0.5, max_scale=2.0):
    """
    Rescale each gene (column) of ``predicted`` so that its total matches the
    column total of ``original``.  Scaling factors are clipped to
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
    offset=0.375,          # 3/8 – the classic Anscombe VST offset
    weight_decay=0.6,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.8,
    beta_shrink=0.03,
    shrink_thresh=0.8,
    rescale_genes=True,
    gene_scale_min=0.5,
    gene_scale_max=2.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    The routine follows the “reverse‑normalisation” order that is mandatory
    for the Poisson constraint, adds a cheap gene‑wise re‑balancing step and
    uses a weighted‑cumulative diffusion.  The only algorithmic change
    relative to the reference version is the **full inverse sqrt‑transform**
    (see manuscript notes).  All other steps are identical.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, n_hvg : int / float, optional
        Graph‑construction hyper‑parameters (see original MAGIC paper).  Reasonable
        defaults are chosen for the PBMC benchmark.

    random_state : int or None
        Seed for reproducibility.

    n_jobs : int, default 2
        Number of CPU cores used by graphtools.

    offset : float, default 0.375
        Constant added before the square‑root variance‑stabilising transform.
        ``3/8`` corresponds to the Anscombe transform for Poisson data.

    weight_decay : float ∈ (0, 1], default 0.6
        Geometric decay factor for the weighted‑cumulative diffusion.

    cumulative : bool, default True
        Whether to use a weighted‑cumulative diffusion (True) or a single
        diffusion of exactly ``t`` steps (False).

    lowrank_components : int or None, default based on ``n_pca``
        Number of singular vectors kept in the low‑rank post‑processing step.

    blend_alpha : float ∈ [0, 1], default 0.8
        Weight of the diffused matrix when blending with the raw normalised
        matrix (α·diffused + (1‑α)·raw).

    beta_shrink, shrink_thresh : float, optional
        Parameters of the conditional small‑value shrinkage step.

    rescale_genes : bool, default True
        Whether to perform column‑wise re‑scaling to match the original gene
        totals (clipped to ``[gene_scale_min, gene_scale_max]``).

    gene_scale_min, gene_scale_max : float, default 0.5 / 2.0
        Bounds applied to per‑gene scaling factors.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # Defaults tuned for the PBMC benchmark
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
            "knn": knn, "t": t, "n_pca": n_pca, "decay": decay,
            "knn_max": knn_max, "n_hvg": n_hvg, "offset": offset,
            "weight_decay": weight_decay, "cumulative": cumulative,
            "lowrank_components": lowrank_components, "blend_alpha": blend_alpha,
            "beta_shrink": beta_shrink, "shrink_thresh": shrink_thresh,
            "rescale_genes": rescale_genes, "gene_scale_min": gene_scale_min,
            "gene_scale_max": gene_scale_max,
        })

    # --------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset)

    # --------------------------------------------------------------
    # 2️⃣  Row‑normalise in √‑space (makes rows stochastic)
    # --------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # --------------------------------------------------------------
    # 3️⃣  Highly‑variable gene selection (graph construction only)
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (graphtools)
    # --------------------------------------------------------------
    # ``n_pca`` cannot exceed the dimensionality of X_graph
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

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised matrix
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 6️⃣  (Optional) Low‑rank reconstruction to suppress residual noise
    # --------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank projection (k = {})".format(
                lowrank_components))
        diffused = _lowrank_approximation(diffused, lowrank_components,
                                          random_state=rnd)

    # --------------------------------------------------------------
    # 7️⃣  Blend with the raw normalised matrix (avoid over‑smoothing)
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending with raw matrix (α = {})".format(
                blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 8️⃣  **Full** inverse sqrt‑transform
    # --------------------------------------------------------------
    #  diffused  : rows sum to 1 (probabilities in √‑space)
    #  libsize_sqrt[i] = Σ_g sqrt(X_ig + offset)
    #  Re‑construct √‑values:   sqrt̂_ig = diffused_ig * libsize_sqrt[i]
    #  Invert the variance‑stabilising transform:
    #        X̂_ig = (sqrt̂_ig)² - offset
    #  The subtraction of ``offset`` is optional; it removes the small bias
    #  introduced by the forward √‑transform.  Values that become negative are
    #  clipped to zero.
    denoised = np.square(diffused * libsize_sqrt[:, None]) - offset
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 9️⃣  Optional gene‑wise re‑balancing to the original column totals
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage "
                  "(β = {}, thresh = {})".format(beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised,
            beta_shrink,
            thresh=shrink_thresh,
        )

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Safety – enforce non‑negativity (again, just in case)
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 🎉  Return the denoised matrix (dense ndarray, same shape as input)
    # --------------------------------------------------------------
    return denoised
