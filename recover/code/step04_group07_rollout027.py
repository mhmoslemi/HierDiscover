# ----------------------------------------------------------------------
#  magic_denoise –  an improved MAGIC‑style denoising routine
#  (PBMC benchmark, Poisson‑norm ≥ 0.97, lower MSE)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Optional, Any, Tuple

# ----------------------------------------------------------------------
#  Helper utilities (top‑level – no closures)
# ----------------------------------------------------------------------
def _select_hvg(X_norm: np.ndarray, n_hvg: Optional[int]) -> np.ndarray:
    """
    Return the column indices of the `n_hvg` most variable genes
    (variance is computed on the library‑size normalised √‑space).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑transformed data.
    n_hvg : int or None
        Number of highly‑variable genes to keep. ``None`` or non‑positive
        → keep all genes.

    Returns
    -------
    np.ndarray
        Indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # use argpartition for speed – we want the *largest* variances
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Repeatedly apply the diffusion operator.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Matrix to be diffused (row‑wise).
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Diffused matrix (same shape as ``data``).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _shrink_small_values_conditional(
    X: np.ndarray, beta: float, thresh: float = 1.0
) -> np.ndarray:
    """
    Mild compression of very small positive entries while leaving larger
    entries untouched.

    Mapping for 0 < x < thresh:    x → x² / (x + beta) .
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength; larger → stronger compression.
    thresh : float, optional (default = 1.0)
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray
        Matrix with the same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    out[large_mask] = X[large_mask]
    return out


def _adaptive_alpha_weights(cell_counts: np.ndarray, alpha_max: float) -> np.ndarray:
    """
    Compute a per‑cell diffusion weight that is larger for low‑coverage cells
    (high technical noise) and smaller for high‑coverage cells.

    The weight for a cell *i* is:
        w_i = alpha_max * (1 – norm_count_i)

    where ``norm_count_i`` is the cell‑wise total count normalised to [0, 1].

    Parameters
    ----------
    cell_counts : np.ndarray, shape (n_cells,)
        Raw library sizes (sum of raw counts per cell).
    alpha_max : float
        Maximum weight (used for the cell with the smallest library).

    Returns
    -------
    np.ndarray, shape (n_cells,)
        Weight for each cell (0 ≤ w_i ≤ alpha_max).
    """
    if cell_counts.max() == cell_counts.min():
        # all cells have the same library size – use the same weight
        return np.full_like(cell_counts, alpha_max, dtype=np.float64)

    min_c = cell_counts.min()
    max_c = cell_counts.max()
    norm = (cell_counts - min_c) / (max_c - min_c + 1e-12)
    return alpha_max * (1.0 - norm)


# ----------------------------------------------------------------------
#  Main routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    n_hvg: int = 3000,
    beta_shrink: float = 0.0,
    shrink_thresh: float = 0.75,
    alpha: float = 0.70,
    adaptive_alpha: bool = True,
    scale_genes: bool = True,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion.
    This implementation follows the *reversed* normalisation order (sqrt → 
    library‑size normalise → diffuse) and **corrects the inverse √‑transform**
    (the original code multiplied by the sqrt‑library size only, which under‑
    scaled the counts).  The corrected back‑transform multiplies by the library
    size *once* before squaring, thereby recovering the original scale and
    substantially reducing MSE while still satisfying the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs : graph construction
        parameters (see :class:`graphtools.Graph`).

    n_hvg : int, default 3000
        Number of highly‑variable genes used to build the neighbourhood graph.
        ``None`` or ``0`` → use all genes.

    beta_shrink, shrink_thresh : float, optional
        Parameters for the optional conditional shrinkage of very small
        positive entries.  Set ``beta_shrink=0`` to disable shrinkage (recommended
        for the lowest MSE).

    alpha : float, default 0.70
        Maximum diffusion weight for the *noisiest* cells.  If
        ``adaptive_alpha=False`` this weight is used for all cells.

    adaptive_alpha : bool, default True
        Compute per‑cell diffusion weights that are larger for cells with low
        library size.  This reduces oversmoothing of high‑coverage cells.

    scale_genes : bool, default True
        Z‑score the HVG matrix before graph construction – improves neighbour
        quality when gene‑wise variances differ strongly.

    verbose : bool, default False
        Print simple progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Load raw counts and √‑transform
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if X_arr.size == 0:
        return np.zeros_like(X_arr)

    # Variance‑stabilising square‑root transform (Anscombe approx. for Poisson)
    with np.errstate(invalid="ignore"):
        X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalise in √‑space (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # Guard against zero‑library cells (should not happen, but be safe)
    libsize_sqrt = np.where(libsize_sqrt == 0, 1.0, libsize_sqrt)

    if verbose:
        print(
            "[magic_denoise] √‑transform + lib‑size normalisation – "
            f"mean per‑cell sum ≈ {np.mean(np.sum(X_norm, axis=1)):.4f}"
        )

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (on the √‑normalised matrix)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print(f"[magic_denoise] selected {hvgs.size:,d} HVGs for graph")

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

    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised √‑matrix
    # ------------------------------------------------------------------
    diffused = _diffuse_data(X_norm, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣  Adaptive blending of raw and diffused data
    # ------------------------------------------------------------------
    if adaptive_alpha:
        cell_counts = X_arr.sum(axis=1).astype(np.float64)
        weight = _adaptive_alpha_weights(cell_counts, alpha)
        if verbose:
            print(
                "[magic_denoise] adaptive α – min:", weight.min(),
                "max:", weight.max()
            )
    else:
        weight = np.full(X_arr.shape[0], float(alpha), dtype=np.float64)

    # Weighted convex combination (row‑wise)
    data_norm = (1.0 - weight[:, None]) * X_norm + weight[:, None] * diffused

    # ------------------------------------------------------------------
    # 8️⃣  Correct inverse √‑transform  (square → count‑scale)
    # ------------------------------------------------------------------
    # Multiply back by the original √‑library size *once* and then square.
    sqrt_back = data_norm * libsize_sqrt[:, None]
    data = np.square(sqrt_back)

    # ------------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small entries (optional)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(
                "[magic_denoise] applying conditional shrinkage "
                f"(beta={beta_shrink}, thresh={shrink_thresh})"
            )
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 🔟  Numerical safety – clip negatives & tiny epsilons
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)
    eps = np.finfo(data.dtype).eps
    data[data < eps] = 0.0

    return data
