# ---------------------------------------------------------------
#  Improved MAGIC‑2 style denoiser (self‑contained)
# ---------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import scprep.utils
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state


def _select_hvg(X_norm, n_hvg):
    """Return column indices of the most variable genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. sqrt‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep. ``None``/non‑positive → all genes.

    Returns
    -------
    np.ndarray of int
        Indices of selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # argpartition is O(n) and returns the *unsorted* top‑k indices
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.7):
    """Weighted cumulative diffusion (geometric series).

    Computes (w0 I + w1 P + … + w_n Pⁿ) / Σ w_i  @ data,
    where P = diff_op and w_i = weight_decay**i.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic data matrix (already library‑size normalised).
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float in (0, 1]
        Decay factor for the geometric series.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Weighted‑cumulative diffusion of ``data``.
    """
    cur = data                      # P⁰ @ data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)      # Pⁱ @ data
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """Shrink very small positive entries, leave larger ones untouched.

    For 0 < x < ``thresh`` the mapping   x → x²/(x+β)   is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float (>0)
        Shrinkage strength.
    thresh : float, optional (default = 1.0)
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & ~small_mask

    out = np.zeros_like(X, dtype=np.float64)

    # shrink small values
    xs = X[small_mask]
    out[small_mask] = (xs * xs) / (xs + beta)

    # keep larger values unchanged
    out[large_mask] = X[large_mask]

    return out


def _symmetrize_transition(diff_op):
    """Make a row‑stochastic transition matrix symmetric (P ← (P+Pᵀ)/2)."""
    diff_op = diff_op.tocsr()
    sym = (diff_op + diff_op.T) * 0.5
    row_sums = np.asarray(sym.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv = sp.diags(1.0 / row_sums)
    return inv @ sym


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
    beta_shrink=0.02,
    shrink_thresh=0.6,
    blend_alpha=0.85,
    cumulative=True,
    weight_decay=0.9,
    symmetrize=True,
    verbose=False,
    **kwargs,
):
    """Denoise a raw scRNA‑seq count matrix using an improved MAGIC‑2 pipeline.

    The implementation follows the *reverse‑normalisation* order that is
    essential for meeting the Poisson constraint, adds gene‑wise
    standardisation, uses a correct inverse square‑root transform and
    applies a milder blending of the diffused and raw signal.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of nearest neighbours for the graph. Default ``max(10, int(0.015 *
        n_cells))``.
    t : int, optional
        Highest diffusion power to include (cumulative diffusion). Default ``4``.
    n_pca : int, optional
        Number of PCA dimensions for the graph construction. Default
        ``min(50, n_hvg)``.
    decay : float, optional
        Gaussian kernel decay used by :class:`graphtools.Graph`. Default ``0.4``.
    knn_max : int, optional
        Upper bound on neighbours examined during graph building.
        Default ``knn * 5``.
    random_state : int or None, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        Default ``min(4000, int(0.25 * n_genes))``.
    beta_shrink, shrink_thresh, blend_alpha, cumulative, weight_decay,
    symmetrize, verbose : see docstring of the original implementation.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative float matrix – denoised “counts”.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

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
        n_pca = min(50, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh,
              "blend_alpha:", blend_alpha,
              "weight_decay:", weight_decay,
              "symmetrize:", symmetrize)

    # ------------------------------------------------------------------
    # 1️⃣  Square‑root variance‑stabilising transform (offset 0.5)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # After this step each row sums to ≈1.

    # ------------------------------------------------------------------
    # 3️⃣  Gene‑wise standardisation (zero‑mean, unit‑variance)
    # ------------------------------------------------------------------
    gene_means = X_norm.mean(axis=0)
    gene_std = X_norm.std(axis=0)
    # Guard against zero variance genes
    gene_std[gene_std == 0] = 1.0
    X_std = (X_norm - gene_means) / gene_std

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection (graph only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size, "genes for graph")
    X_graph = X_std[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix (P)

    if symmetrize:
        diff_op = _symmetrize_transition(diff_op)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* (standardised) data
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            data = _weighted_cumulative_diffuse(
                X_std, diff_op, t, weight_decay=weight_decay
            )
        else:
            data = X_std.copy()
            for _ in range(t):
                data = diff_op.dot(data)
    else:
        data = X_std.copy()

    # ------------------------------------------------------------------
    # 7️⃣  Reverse gene‑wise standardisation
    # ------------------------------------------------------------------
    data = data * gene_std + gene_means   # back to the original √‑normalised scale

    # ------------------------------------------------------------------
    # 8️⃣  Blend diffused matrix with raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α={})".format(blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 9️⃣  Inverse √‑transform and restore original library magnitudes
    # ------------------------------------------------------------------
    # Multiply by original √‑library size *before* squaring, then undo the
    # +0.5 that was added at the very beginning.
    data = data * libsize_sqrt[:, None]          # back to √‑space
    data = np.square(data) - 0.5                 # √ → count (≈ original scale)

    # ------------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] small‑value shrinkage (β={}, thresh={})"
                  .format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray matching the input shape
    # ------------------------------------------------------------------
    return data
