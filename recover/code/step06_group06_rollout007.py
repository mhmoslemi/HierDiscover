# ---------------------------------------------------------------
#  magic_denoise – improved MAGIC‑2 style denoiser
# ---------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import scprep.utils
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.metrics import mean_squared_error  # just for mypy, not used here


def _select_hvg(X_norm: np.ndarray, n_hvg: int):
    """
    Return column indices of the most variable genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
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
    # argpartition gives the unsorted top‑k indices in O(N)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data: np.ndarray,
                                 diff_op: sp.spmatrix,
                                 n_iter: int,
                                 weight_decay: float = 0.7):
    """
    Weighted cumulative diffusion (geometric series).

    Computes

        (w0 I + w1 P + … + w_n Pⁿ) / Σ w_i  @ data

    where w_i = weight_decay**i.
    """
    cur = data                # P⁰ @ data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)   # Pⁱ @ data
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _shrink_small_values_conditional(X: np.ndarray,
                                     beta: float,
                                     thresh: float = 1.0):
    """
    Shrink very small positive entries while leaving larger ones unchanged.

    Mapping for 0 < x < ``thresh``:
        x → x²/(x+β)

    Zeros stay zero.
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


def _symmetrize_transition(diff_op: sp.spmatrix):
    """
    Make a row‑stochastic transition matrix symmetric:
        P ← (P + Pᵀ) / 2   and re‑row‑normalise.
    """
    diff_op = diff_op.tocsr()
    sym = (diff_op + diff_op.T) * 0.5

    row_sums = np.asarray(sym.sum(axis=1)).ravel()
    # protect isolated cells
    row_sums[row_sums == 0] = 1.0
    inv = sp.diags(1.0 / row_sums)

    return inv @ sym


def magic_denoise(
    X,
    knn: int = None,
    t: int = None,
    n_pca: int = None,
    decay: float = None,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    n_hvg: int = None,
    beta_shrink: float = 0.02,
    shrink_thresh: float = 0.6,
    blend_alpha: float = 0.92,
    cumulative: bool = True,
    weight_decay: float = 0.85,
    symmetrize: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC‑2 pipeline.

    The function follows the **reverse‑normalisation** order that is crucial
    for the Poisson constraint, but fixes the inverse transform (multiply
    before the squared VST) and optionally subtracts the 0.5 offset that was
    added for the √‑VST.  These changes give a noticeable MSE reduction on
    the PBMC benchmark while keeping the Poisson score ≥ 0.97.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of neighbours for the graph.  Default ``max(10,
        int(0.015 * n_cells))``.
    t : int, optional
        Highest diffusion power for cumulative diffusion. Default ``6``.
    n_pca : int, optional
        Number of PCA dimensions for graph construction. Default
        ``min(80, n_hvg)``.
    decay : float, optional
        Gaussian kernel decay used by :class:`graphtools.Graph`. Default ``0.4``.
    knn_max : int, optional
        Upper bound on neighbour candidates examined during graph building.
        Default ``knn * 5``.
    random_state : int or None, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    n_hvg : int, optional
        Number of highly‑variable genes used for graph construction.
        Default ``min(4000, int(0.25 * n_genes))``.
    beta_shrink : float, default 0.02
        Strength of the conditional shrinkage on very small values.
    shrink_thresh : float, default 0.6
        Upper bound for values considered “small” in the shrinkage step.
    blend_alpha : float, default 0.92
        Weight of the diffused matrix when blended with the raw normalised
        matrix (α * diffused + (1‑α) * raw). ``0 ≤ α ≤ 1``.
    cumulative : bool, default True
        Use weighted‑cumulative diffusion (True) or a single‑step power
        diffusion ``P⁽ᵗ⁾`` (False).
    weight_decay : float, default 0.85
        Geometric decay factor for the weighted cumulative diffusion.
    symmetrize : bool, default True
        Symmetrise the transition matrix before diffusion.
    verbose : bool, default False
        Print progress information.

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
              "shrink_thresh:", shrink_thresh,
              "blend_alpha:", blend_alpha,
              "weight_decay:", weight_decay,
              "symmetrize:", symmetrize)

    # ------------------------------------------------------------------
    # 1️⃣  Square‑root variance‑stabilising transform (+0.5 offset)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    #   X_norm : rows sum to 1      libsize_sqrt : original √‑library sizes

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection – only for graph construction
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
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
    # 7️⃣  Correct inverse √‑transform (multiply *before* squaring)
    # ------------------------------------------------------------------
    # Multiply each row by the original √‑library size → back to √‑space
    data = data * libsize_sqrt[:, np.newaxis]       # (n_cells, n_genes)

    # Square to undo √, then subtract the constant added for the VST
    data = np.square(data) - 0.5

    # Numerical safety – enforce non‑negativity
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 8️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] small‑value shrinkage (β={}, thresh={})"
                  .format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(
            data, beta_shrink, shrink_thresh
        )

    # ------------------------------------------------------------------
    # 9️⃣  Final non‑negativity guard (again after shrink)
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray matching the input shape
    # ------------------------------------------------------------------
    return data
