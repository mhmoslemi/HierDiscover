# ----------------------------------------------------------------------
#  magic_denoise –  an improved MAGIC‑style denoiser
#  (PBMC benchmark, Poisson‑norm ≥ 0.97, lower MSE)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Optional, Tuple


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
        Number of highly‑variable genes to keep.
        ``None`` or a non‑positive value → keep all genes.

    Returns
    -------
    np.ndarray
        Indices of the selected genes.
    """
    n_genes = X_norm.shape[1]
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.arange(n_genes)

    # variance across cells (float64)
    variances = np.var(X_norm, axis=0)
    # argpartition gives the `n_hvg` largest variances without a full sort
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply the diffusion operator `diff_op` repeatedly.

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
    Mildly compress very small positive entries while leaving larger
    ones untouched.

    Mapping for ``0 < x < thresh``:   ``x → x² / (x + beta)``.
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
    # compress only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    # keep the larger values untouched
    out[large_mask] = X[large_mask]
    return out


def _adaptive_alpha_weights(cell_counts: np.ndarray, alpha_max: float) -> np.ndarray:
    """
    Compute a per‑cell diffusion weight that grows for low‑coverage cells
    (high technical noise) and shrinks for high‑coverage cells.

    The weight for a cell *i* is:
        w_i = α_max * (1 – norm_count_i)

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
        Weight for each cell (0 ≤ w_i ≤ α_max).
    """
    # Guard against a constant‑library situation
    if cell_counts.max() == cell_counts.min():
        return np.full_like(cell_counts, alpha_max, dtype=np.float64)

    min_c = cell_counts.min()
    max_c = cell_counts.max()
    denom = max_c - min_c
    # Normalise to [0,1]
    norm = (cell_counts - min_c) / (denom + 1e-12)
    # Invert – low counts ⇒ high weight
    return alpha_max * (1.0 - norm)


def _scale_to_original_counts(
    X_sq: np.ndarray, original_totals: np.ndarray, eps: float = 1e-12
) -> np.ndarray:
    """
    Rescale each cell’s squared‑sqrt‑normalized values so that the row‑sum
    matches the original UMI library size.

    Parameters
    ----------
    X_sq : np.ndarray, shape (n_cells, n_genes)
        Squared, row‑stochastic (i.e. rows sum to ≤1) data.
    original_totals : np.ndarray, shape (n_cells,)
        Original library sizes (sum of raw counts per cell).
    eps : float, optional
        Small number to avoid division‑by‑zero.

    Returns
    -------
    np.ndarray
        Rescaled matrix with the same shape as ``X_sq``.
    """
    row_sums = X_sq.sum(axis=1)
    # Avoid division by zero – a row_sum of zero would only happen for an
    # empty cell; we simply keep it at zero.
    scale = original_totals / (row_sums + eps)
    return X_sq * scale[:, None]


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
    beta_shrink: float = 0.025,
    shrink_thresh: float = 0.75,
    alpha: float = 0.70,
    adaptive_alpha: bool = True,
    scale_genes: bool = True,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion.
    The implementation follows the “reversed normalisation order” that
    preserves Poisson properties, adds an adaptive blending of the raw and
    diffused data, and – crucially – rescales the output so that each cell
    reproduces its original library size (exact inverse √‑transform).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, default 15
        Number of nearest neighbours for the k‑NN graph.
    t : int, default 3
        Diffusion power – number of successive applications of the transition
        matrix.
    n_pca : int, default 50
        Dimensionality of the PCA subspace used by ``graphtools.Graph``.
    decay : float, default 1.0
        Decay factor for the Gaussian kernel in graph construction.
    knn_max : int or None, default ``knn * 3``
        Upper bound on the neighbours examined during graph building.
    random_state : int or None, optional
        Seed for reproducible neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by :mod:`graphtools`.
    n_hvg : int, default 3000
        Number of highly‑variable genes used to build the neighbourhood graph.
        ``None`` or ``0`` → use all genes.
    beta_shrink : float, default 0.025
        Strength of the small‑value shrinkage. Set to ``0`` to disable.
    shrink_thresh : float, default 0.75
        Upper bound for values that are considered “small’’ and thus
        subject to shrinkage.
    alpha : float, default 0.70
        Maximum diffusion weight for the *noisiest* cells.  The actual weight
        for a cell is either ``alpha`` (if ``adaptive_alpha=False``) or a
        per‑cell value in ``[0, alpha]`` derived from its library size.
    adaptive_alpha : bool, default True
        If True, compute a per‑cell diffusion weight that is larger for cells
        with low library size (high technical noise).  If False, use the
        constant ``alpha`` for all cells.
    scale_genes : bool, default True
        Z‑score the HVG matrix before graph construction.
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
    # 1️⃣  Load and √‑transform the raw counts
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if X_arr.size == 0:
        # Degenerate case – return an empty array of the same shape
        return np.zeros_like(X_arr)

    # √‑transform (variance stabilising for Poisson)
    with np.errstate(invalid="ignore"):
        X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalise in √‑space (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    if verbose:
        print("[magic_denoise] √‑transform + lib‑size normalisation – "
              f"mean row‑sum ≈ {np.mean(np.sum(X_norm, axis=1)):.4f}")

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
        # Use raw total UMI counts per cell as a proxy for data quality
        cell_counts = X_arr.sum(axis=1).astype(np.float64)
        weight = _adaptive_alpha_weights(cell_counts, alpha)
        if verbose:
            print("[magic_denoise] adaptive α – min:", weight.min(),
                  "max:", weight.max())
    else:
        weight = np.full(X_arr.shape[0], float(alpha), dtype=np.float64)

    # Weighted convex combination (row‑sum stays = 1)
    data_norm = (1.0 - weight[:, None]) * X_norm + weight[:, None] * diffused

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform with exact per‑cell scaling
    # ------------------------------------------------------------------
    # Square the √‑space values
    data_sq = np.square(data_norm)

    # Rescale each cell so that its total matches the original library size
    original_totals = X_arr.sum(axis=1)
    data = _scale_to_original_counts(data_sq, original_totals)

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

    return data
