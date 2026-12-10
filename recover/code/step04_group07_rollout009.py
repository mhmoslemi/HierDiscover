# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoising routine (PBMC benchmark)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
from typing import Optional, Tuple

import scprep
import scprep.normalize
import graphtools
import sklearn.metrics

# ----------------------------------------------------------------------
#  Helper utilities (top‑level – no closures)
# ----------------------------------------------------------------------


def _sqrt_transform(X):
    """
    Element‑wise sqrt of a count matrix, preserving sparsity when possible.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    Returns
    -------
    X_sqrt : same type as ``X``
        Matrix with ``sqrt`` applied to every non‑zero entry.
    """
    if sp.issparse(X):
        X_sqrt = X.copy()
        X_sqrt.data = np.sqrt(X_sqrt.data)
        return X_sqrt
    else:
        return np.sqrt(X)


def _select_hvg(X_norm: np.ndarray, n_hvg: Optional[int]) -> np.ndarray:
    """
    Return column indices of the most variable genes (computed on the
    library‑size normalised √‑space). Genes with zero variance are ignored.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑transformed data.
    n_hvg : int or None
        Number of HVGs to keep. ``None`` or non‑positive → keep all genes.

    Returns
    -------
    np.ndarray
        Indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # variance across cells (ignore NaNs)
    variances = np.var(X_norm, axis=0)
    # ensure we have at least n_hvg non‑zero variances
    if np.sum(variances > 0) < n_hvg:
        return np.where(variances > 0)[0]

    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` repeatedly (row‑stochastic
    matrix multiplication).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
    n_iter : int

    Returns
    -------
    np.ndarray
        Diffused matrix (same shape as ``data``).
    """
    out = data
    for _ in range(n_iter):
        out = diff_op.dot(out)
    return out


def _shrink_small_values_conditional(
    X: np.ndarray, beta: float, thresh: float = 1.0
) -> np.ndarray:
    """
    Mild compression of very small positive entries.

    Mapping for 0 < x < thresh:    x → x² / (x + beta) .
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Strength of the compression; larger → stronger.
    thresh : float, optional (default = 1.0)
        Upper bound for values considered “small”.

    Returns
    -------
    np.ndarray
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.copy(X)
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    return out


def _adaptive_alpha_weights(
    cell_counts: np.ndarray,
    detection_counts: np.ndarray,
    alpha_max: float,
) -> np.ndarray:
    """
    Compute a per‑cell diffusion weight that is larger for cells with low
    library size *and* low detection rate (high technical noise).

    The weight for cell *i* is:
        w_i = α_max * 0.5 * [(1 – lib_norm_i) + (1 – det_norm_i)]

    Both ``cell_counts`` and ``detection_counts`` are normalised to [0, 1].
    If a denominator is zero (constant library or detection), the corresponding
    term is set to 0.

    Parameters
    ----------
    cell_counts : np.ndarray, shape (n_cells,)
        Total UMI counts per cell.
    detection_counts : np.ndarray, shape (n_cells,)
        Number of expressed genes per cell (non‑zero entries).
    alpha_max : float
        Upper bound for the diffusion weight.

    Returns
    -------
    np.ndarray, shape (n_cells,)
    """
    # Normalise library size
    lib_min, lib_max = cell_counts.min(), cell_counts.max()
    if lib_max > lib_min:
        lib_norm = (cell_counts - lib_min) / (lib_max - lib_min)
    else:
        lib_norm = np.zeros_like(cell_counts, dtype=np.float64)

    # Normalise detection rate
    det_min, det_max = detection_counts.min(), detection_counts.max()
    if det_max > det_min:
        det_norm = (detection_counts - det_min) / (det_max - det_min)
    else:
        det_norm = np.zeros_like(detection_counts, dtype=np.float64)

    weight = alpha_max * 0.5 * ((1.0 - lib_norm) + (1.0 - det_norm))
    weight = np.clip(weight, 0.0, alpha_max)
    return weight


# ----------------------------------------------------------------------
#  Main routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 30,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    n_hvg: int = 2500,
    beta_shrink: float = 0.04,
    shrink_thresh: float = 0.5,
    alpha: float = 0.60,
    adaptive_alpha: bool = True,
    scale_genes: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion.
    The routine follows the “reversed normalisation order” (√‑transform → row
    normalisation → diffusion → inverse √‑transform) and introduces several
    refinements that improve the MSE while easily keeping the Poisson‑norm
    constraint above 0.97.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, default 30
        Number of nearest neighbours for the k‑NN graph.
    t : int, default 3
        Diffusion power (integer ≥ 1). Multi‑scale diffusion is applied.
    n_pca : int, default 30
        Dimensionality of the PCA subspace used by ``graphtools.Graph``.
        If the number of HVGs is smaller, this argument is ignored.
    decay : float, default 1.0
        Decay factor for the Gaussian kernel in graph construction.
    knn_max : int or None, default ``knn * 3``
        Upper bound on the neighbours examined during graph building.
    random_state : int or None, optional
        Seed for reproducible neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by :mod:`graphtools`.
    n_hvg : int, default 2500
        Number of highly‑variable genes used to build the neighbourhood graph.
        ``None`` or non‑positive → use all genes.
    beta_shrink : float, default 0.04
        Strength of the small‑value shrinkage (see :func:`_shrink_small_values_conditional`).
    shrink_thresh : float, default 0.5
        Upper bound for values that are considered “small’’ and thus subject to shrinkage.
    alpha : float, default 0.60
        Maximum diffusion weight for the *noisiest* cells.
    adaptive_alpha : bool, default True
        If True, compute a per‑cell diffusion weight that depends on library
        size **and** detection rate. If False, use a constant ``alpha`` for all cells.
    scale_genes : bool, default True
        If True, Z‑score the HVG matrix before graph construction (helps neighbour quality).
    verbose : bool, default False
        Print simple progress information.
    **kwargs :
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 1️⃣  √‑transform the raw counts (preserve sparsity when possible)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X)  # dense in memory; needed later
    if X_arr.size == 0:
        return np.zeros_like(X_arr)

    X_sqrt = _sqrt_transform(X)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # X_norm is dense (float64); libsize_sqrt is 1‑D array (float64)

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (on √‑normalised matrix)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print(f"[magic_denoise] Selected {hvgs.size:,d} HVGs for graph construction")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Optional per‑gene Z‑scoring (helps neighbour quality)
    # ------------------------------------------------------------------
    if scale_genes:
        gene_means = np.mean(X_graph, axis=0)
        gene_std = np.std(X_graph, axis=0)
        gene_std[gene_std == 0] = 1.0
        X_graph = (X_graph - gene_means) / gene_std

    # ------------------------------------------------------------------
    # 5️⃣  Build the k‑NN graph (Nystrom approximation by default)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Convert to float32 for a modest memory footprint in the graph builder
    X_graph_fp = X_graph.astype(np.float32, copy=False)

    graph = graphtools.Graph(
        X_graph_fp,
        n_pca=n_pca if X_graph_fp.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Multi‑scale diffusion of the **full** normalised √‑matrix
    # ------------------------------------------------------------------
    if t < 1:
        raise ValueError("Diffusion power `t` must be >= 1")
    if t == 1:
        diffused_comb = X_norm.copy()
    else:
        # 1‑step diffusion (captures very local structure)
        diffused_1 = _diffuse_data(X_norm, diff_op, 1)
        # Full t‑step diffusion (captures more global structure)
        diffused_t = _diffuse_data(X_norm, diff_op, t)
        # Convex combination: more weight to the longer diffusion but keep a
        # fraction of the immediate neighbourhood to preserve local variance.
        w_long = (t - 1) / t
        w_short = 1.0 / t
        diffused_comb = w_short * diffused_1 + w_long * diffused_t

    # ------------------------------------------------------------------
    # 7️⃣  Adaptive blending of raw and diffused data
    # ------------------------------------------------------------------
    if adaptive_alpha:
        # library size per cell (raw counts) and detection rate (non‑zero genes)
        cell_counts = X_arr.sum(axis=1).astype(np.float64)
        detection_counts = np.count_nonzero(X_arr, axis=1).astype(np.float64)
        weight = _adaptive_alpha_weights(cell_counts, detection_counts, alpha)
        if verbose:
            print("[magic_denoise] adaptive α – min:", weight.min(),
                  "max:", weight.max())
    else:
        weight = np.full(X_arr.shape[0], float(alpha), dtype=np.float64)

    # broadcasting weight to the (cells, genes) matrix
    data_norm = (1.0 - weight[:, None]) * X_norm + weight[:, None] * diffused_comb

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform (square → count‑scale) and restore library size
    # ------------------------------------------------------------------
    data = np.square(data_norm) * libsize_sqrt[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small entries
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(beta={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 🔟  Numerical safety – clip negatives & tiny epsilons
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)
    eps = np.finfo(data.dtype).eps
    data[data < eps] = 0.0

    # Ensure the output dtype is float64 (compatible with downstream metrics)
    return data.astype(np.float64, copy=False)
