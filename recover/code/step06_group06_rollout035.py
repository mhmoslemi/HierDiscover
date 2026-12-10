# ---------------------------------------------------------------
#  Improved MAGIC‑2 style denoiser (single‑file, no side‑effects)
# ---------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import scprep.utils
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state


# ------------------------------------------------------------------
# Helper functions (top‑level – no closures)
# ------------------------------------------------------------------

def _select_hvg_dispersion(X_norm, n_hvg):
    """
    Select the most variable genes using dispersion (var/mean).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised (√‑space) data.
    n_hvg : int or None
        Number of genes to keep.  ``None``/non‑positive → all genes.

    Returns
    -------
    np.ndarray of int
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Mean and variance across cells
    mean = np.mean(X_norm, axis=0)
    var = np.var(X_norm, axis=0)

    # Dispersion = variance / mean (add epsilon to avoid divide‑by‑zero)
    disp = var / (mean + 1e-12)

    # Argpartition gives the *unsorted* top‑k indices in O(n)
    hvgs = np.argpartition(-disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.7):
    """
    Compute a weighted sum of diffusion powers:

        (w0 I + w1 P + … + w_n Pⁿ) / Σ w_i  @ data

    where w_i = weight_decay**i (geometric series).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix (already library‑size normalised).
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix (P).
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
    """
    Shrink very small positive entries while leaving larger ones unchanged.

    For 0 < x < ``thresh`` the mapping   x → x²/(x+β)   is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength (β > 0).
    thresh : float, optional (default = 1.0)
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray with the same shape as ``X``.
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
    """
    Make a row‑stochastic transition matrix symmetric:
        P ← (P + Pᵀ)/2  and renormalise rows.

    Parameters
    ----------
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)

    Returns
    -------
    scipy.sparse.csr_matrix, row‑stochastic.
    """
    diff_op = diff_op.tocsr()
    sym = (diff_op + diff_op.T) * 0.5
    row_sums = np.asarray(sym.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv = sp.diags(1.0 / row_sums)
    return inv @ sym


# ------------------------------------------------------------------
# Main denoiser
# ------------------------------------------------------------------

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
    blend_alpha=0.92,
    cumulative=True,
    weight_decay=0.85,
    symmetrize=True,
    sqrt_offset=0.5,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC‑2 pipeline.

    The algorithm follows the **reverse‑normalisation** order (√‑transform → library‑size
    normalisation → diffusion → undo √‑transform → per‑cell rescaling to the original
    UMI count) which is crucial for satisfying the Poisson constraint,
    and adds a dispersion‑based HVG selection and an optional stronger small‑value
    shrinkage.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, optional
        Number of nearest neighbours for the graph.
        Default ``max(10, int(0.015 * n_cells))``.
    t : int, optional
        Highest diffusion power to include (cumulative diffusion). Default ``6``.
    n_pca : int, optional
        Number of PCA dimensions for the graph construction.
        Default ``min(80, n_hvg)``.
    decay : float, optional
        Gaussian kernel decay used by :class:`graphtools.Graph`. Default ``0.4``.
    knn_max : int, optional
        Upper bound on neighbours examined during graph building.
        Default ``knn * 5``.
    random_state : int or None, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        Default ``min(4000, int(0.25 * n_genes))``.
    beta_shrink : float, default 0.02
        Strength of the conditional shrinkage on very small values.
    shrink_thresh : float, default 0.6
        Upper bound for values considered “small” in the shrinkage step.
    blend_alpha : float, default 0.92
        Weight of the diffused matrix when blended with the raw normalised
        matrix (α * diffused + (1‑α) * raw).  ``0 ≤ α ≤ 1``.
    cumulative : bool, default True
        If ``True`` use weighted‑cumulative diffusion; otherwise a single
        power diffusion of exactly ``t`` steps.
    weight_decay : float, default 0.85
        Geometric decay factor for the weighted cumulative diffusion.
    symmetrize : bool, default True
        Symmetrise the transition matrix before diffusion.
    sqrt_offset : float, default 0.5
        Offset added before the √‑transform (sqrt(x + offset)).
    verbose : bool, default False
        Print progress information.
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
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh, "blend_alpha:", blend_alpha,
              "weight_decay:", weight_decay, "symmetrize:", symmetrize)

    # ------------------------------------------------------------------
    # 1️⃣  Square‑root variance‑stabilising transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_offset)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    # rows will sum to ≈1 after this step
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # Keep the original total UMI count per cell – needed for the final
    # per‑cell rescaling step.
    raw_counts = X_arr.sum(axis=1).astype(np.float64)  # shape (n_cells,)

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (graph only) – dispersion based
    # ------------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size, "genes for graph")
    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (graphtools)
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
    # 5️⃣  Diffuse the *full* normalised data
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            data = _weighted_cumulative_diffuse(
                X_norm, diff_op, t, weight_decay=weight_decay
            )
        else:
            data = X_norm.copy()
            for _ in range(t):
                data = diff_op.dot(data)
    else:
        data = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Blend diffused matrix with raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α={})".format(blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse √‑transform
    # ------------------------------------------------------------------
    data = np.square(data)   # (√‑space)² → counts‑scale (still normalised)

    # ------------------------------------------------------------------
    # 8️⃣  Rescale each cell to its original total UMI count
    # ------------------------------------------------------------------
    # After the previous step each row sums to some value ≠ 1.
    row_sums = data.sum(axis=1)
    # Protect against division by zero (should not happen for real data)
    row_sums[row_sums == 0] = 1.0
    scaling_factors = raw_counts / row_sums
    data = data * scaling_factors[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] small‑value shrinkage (β={}, thresh={})"
                  .format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(
            data, beta_shrink, shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🔟  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray (same shape as input)
    # ------------------------------------------------------------------
    return data
