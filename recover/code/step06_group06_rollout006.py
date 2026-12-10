# ---------------------------------------------------------------
#  Improved MAGIC‑2 style denoiser (PBMC‑focused)
# ---------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import scprep.utils
import scprep.normalize
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state


def _select_hvg(X_norm, n_hvg):
    """Select the most variable genes (columns) from a normalized matrix."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # argpartition gives the n_hvg largest variances in O(N)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.9):
    """
    Compute a weighted sum of diffusion powers:
        (w0·I + w1·P + … + wn·Pⁿ) / Σw_i  @ data
    with geometric weights w_i = weight_decay**i.
    """
    cur = data                 # P⁰ @ data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)          # Pⁱ @ data
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _symmetrize_transition(diff_op):
    """Make a row‑stochastic transition matrix symmetric (P ← (P+Pᵀ)/2)."""
    diff_op = diff_op.tocsr()
    sym = (diff_op + diff_op.T) * 0.5
    row_sums = np.asarray(sym.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv = sp.diags(1.0 / row_sums)
    return inv @ sym


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink values   0 < x < thresh   via   x → x²/(x+β) .
    Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos = X > 0
    small = pos & (X < thresh)
    large = pos & ~small

    out = np.zeros_like(X, dtype=np.float64)

    xs = X[small]
    out[small] = (xs * xs) / (xs + beta)

    out[large] = X[large]
    return out


def _preserve_gene_means(raw_norm, diffused):
    """
    Rescale each gene (column) of the diffused matrix so that its mean
    matches the mean in the raw √‑normalised matrix.
    """
    raw_means = np.mean(raw_norm, axis=0)          # (n_genes,)
    diff_means = np.mean(diffused, axis=0)

    # avoid division by zero – if a gene is completely zero after diffusion,
    # keep the raw mean (which will be zero as well)
    scale = np.ones_like(raw_means)
    nz = diff_means > 0
    scale[nz] = raw_means[nz] / diff_means[nz]

    return diffused * scale   # broadcasting over rows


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
    beta_shrink=0.025,
    shrink_thresh=0.6,
    blend_alpha=0.90,
    cumulative=True,
    weight_decay=0.90,
    symmetrize=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑2 pipeline.
    The implementation follows the *reverse‑normalisation* order that is
    required to meet the Poisson constraint and adds a few fixes that lower
    the log‑normalised MSE on the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : see original
        implementation – default values are tuned for PBMC.
    n_hvg : int or None, default ``min(4000, 0.25·n_genes)``.
        Number of highly‑variable genes used for graph construction.
    beta_shrink, shrink_thresh : float, default 0.025 / 0.6.
        Conditional shrinkage applied to very small positive entries.
    blend_alpha : float in [0,1], default 0.90.
        Weight of the diffused matrix when blended with the raw √‑normalised
        matrix (α·diffused + (1‑α)·raw).
    cumulative : bool, default True.
        Whether to use weighted‑cumulative diffusion (True) or a single
        power diffusion of exactly ``t`` steps (False).
    weight_decay : float in (0,1], default 0.90.
        Geometric decay for the weighted‑cumulative diffusion.
    symmetrize : bool, default True.
        Whether to symmetrise the transition matrix before diffusion.
    verbose : bool, default False.
        Print progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative float matrix – denoised “counts”.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic validation & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 6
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
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca,
              "decay:", decay, "n_hvg:", n_hvg,
              "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh,
              "blend_alpha:", blend_alpha,
              "weight_decay:", weight_decay,
              "symmetrize:", symmetrize)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform (with a small offset)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in the √‑space (rows sum ≈ 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # X_norm.shape == (n_cells, n_genes)   each row ≈ 1

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (graph only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG‑selection →", hvgs.size, "genes for graph")
    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix (P)

    if symmetrize:
        diff_op = _symmetrize_transition(diff_op)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the full √‑normalised matrix
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _weighted_cumulative_diffuse(
                X_norm, diff_op, t, weight_decay=weight_decay
            )
        else:
            diffused = X_norm.copy()
            for _ in range(t):
                diffed = diff_op.dot(diffused)
                diffused = diffed
    else:
        diffused = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Optional blending with the raw √‑normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α={})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Preserve gene‑wise means (helps log‑MSE)
    # ------------------------------------------------------------------
    diffused = _preserve_gene_means(X_norm, diffused)

    # ------------------------------------------------------------------
    # 8️⃣  Exact inverse √‑transform (back to counts‑scale)
    # ------------------------------------------------------------------
    # bring back to the original √‑space
    data_sqrt = diffused * libsize_sqrt[:, None]          # (√‑space)
    denoised = np.square(data_sqrt) - 0.5                 # X ≈ (√)² – 0.5
    np.maximum(denoised, 0, out=denoised)                # enforce non‑negativity

    # ------------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small values (improves Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] small‑value shrinkage (β={}, thresh={})"
                  .format(beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray matching the input shape
    # ------------------------------------------------------------------
    return denoised
