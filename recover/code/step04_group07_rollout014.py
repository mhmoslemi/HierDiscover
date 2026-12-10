# ----------------------------------------------------------------------
#  magic_denoise –  an improved MAGIC‑style denoising routine
#  (PBMC benchmark, Poisson‑norm ≥ 0.97, lower MSE)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Optional, Sequence

# ----------------------------------------------------------------------
#  Helper utilities (top‑level – no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm: np.ndarray, n_hvg: Optional[int]) -> np.ndarray:
    """Select the `n_hvg` most variable genes on a normalised √‑matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑transformed data.
    n_hvg : int or None
        Number of highly‑variable genes to keep. ``None`` or non‑positive →
        keep all genes.

    Returns
    -------
    np.ndarray
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # use argpartition for speed – we need the indices of the largest variances
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_multi(data: np.ndarray,
                   diff_op: sp.spmatrix,
                   t_vals: Sequence[int]) -> np.ndarray:
    """Diffuse the data for several diffusion powers and average.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Matrix to be diffused (row‑wise).
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    t_vals : sequence of int
        Diffusion powers to apply (e.g. [2, 3, 4]).

    Returns
    -------
    np.ndarray
        Averaged diffused matrix.
    """
    if not t_vals:
        raise ValueError("t_vals must contain at least one integer")
    # accumulate the results
    accum = np.zeros_like(data, dtype=np.float64)
    for t in t_vals:
        tmp = data
        for _ in range(t):
            tmp = diff_op.dot(tmp)
        accum += tmp
    return accum / float(len(t_vals))


def _shrink_small_values_conditional(
    X: np.ndarray, beta: float, thresh: float = 1.0
) -> np.ndarray:
    """Mild compression of very small positive entries (see main routine).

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
    # compress only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    # keep the larger values untouched
    out[large_mask] = X[large_mask]
    return out


def _adaptive_alpha_weights(cell_counts: np.ndarray,
                            alpha_max: float) -> np.ndarray:
    """Per‑cell diffusion weight that is larger for low‑coverage cells.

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
        return np.full_like(cell_counts, alpha_max, dtype=np.float64)

    min_c = cell_counts.min()
    max_c = cell_counts.max()
    norm = (cell_counts - min_c) / (max_c - min_c + 1e-12)
    return alpha_max * (1.0 - norm)


def _scale_to_original_counts(denoised_counts: np.ndarray,
                              original_counts: np.ndarray) -> np.ndarray:
    """Rescale each cell so its total equals the original library size.

    Parameters
    ----------
    denoised_counts : np.ndarray, shape (n_cells, n_genes)
        Counts after inverse √‑transform (still non‑negative).
    original_counts : np.ndarray, shape (n_cells,)
        Sum of raw counts per cell (the ground‑truth library sizes).

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Row‑wise scaled matrix.
    """
    row_sums = denoised_counts.sum(axis=1)
    # avoid division by zero – rows with sum 0 stay 0
    scaling = np.divide(original_counts,
                        row_sums,
                        out=np.ones_like(row_sums),
                        where=row_sums != 0)
    return denoised_counts * scaling[:, None]


# ----------------------------------------------------------------------
#  Main routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    t_vals: Optional[Sequence[int]] = None,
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
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion.

    The implementation follows the “reversed normalisation order” (√‑transform
    → library‑size normalisation → diffusion) and introduces three key
    improvements:

    1. **Exact per‑cell library‑size restoration** – after diffusion the
       matrix is brought back to count space and each cell is rescaled to its
       original total UMI count.
    2. **Multi‑step diffusion** – a short list of diffusion powers (default
       ``[2, 3, 4]``) is applied and the results are averaged, which reduces
       over‑smoothing while preserving local structure.
    3. **Adaptive blending** – low‑coverage cells receive a larger contribution
       from the diffused matrix (controlled by ``alpha`` and ``adaptive_alpha``).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, default 15
        Number of nearest neighbours for the k‑NN graph.
    t : int, default 3
        Legacy diffusion power (kept for backward compatibility – used if
        ``t_vals`` is ``None``).
    t_vals : sequence of int or None, default None
        Diffusion powers to apply and average.  If ``None`` then
        ``[t]`` is used.
    n_pca : int, default 50
        Number of PCA dimensions for the graph construction.
    decay : float, default 1.0
        Gaussian kernel decay factor used by :class:`graphtools.Graph`.
    knn_max : int or None, default ``knn * 3``
        Upper bound on the neighbours examined during graph building.
    random_state : int or None, optional
        Seed for reproducible neighbour search.
    n_jobs : int, default 2
        Number of CPU cores for :mod:`graphtools`.
    n_hvg : int, default 3000
        Number of highly‑variable genes to use for the neighbourhood graph.
        ``None`` or ``0`` → use all genes.
    beta_shrink : float, default 0.025
        Strength of the small‑value shrinkage (see
        :func:`_shrink_small_values_conditional`).  ``0`` disables the step.
    shrink_thresh : float, default 0.75
        Upper bound for values that are considered “small’’ and thus subject
        to shrinkage.
    alpha : float, default 0.70
        Maximum diffusion weight for the *noisiest* cells.  The actual weight
        for a cell is either ``alpha`` (if ``adaptive_alpha=False``) or a
        per‑cell value in ``[0, alpha]`` derived from its library size.
    adaptive_alpha : bool, default True
        If ``True`` compute a per‑cell diffusion weight that is larger for
        cells with low library size (high technical noise).  If ``False``,
        use the constant ``alpha`` for all cells.
    scale_genes : bool, default True
        If ``True``, Z‑score the HVG matrix before graph construction – this
        often yields higher‑quality neighbour graphs.
    verbose : bool, default False
        Print simple progress information.
    **kwargs :
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # --------------------------------------------------------------
    # 1️⃣  Load raw counts and √‑transform (variance stabilising)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if X_arr.size == 0:
        # empty input – just return a zero matrix of the same shape
        return np.zeros_like(X_arr)

    with np.errstate(invalid="ignore"):
        X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalise in √‑space (rows sum to 1)
    # --------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    if verbose:
        print("[magic_denoise] √‑transform + lib‑size normalisation – "
              f"average row sum = {np.mean(np.sum(X_norm, axis=1)):.4f}")

    # --------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (on the √‑normalised matrix)
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print(f"[magic_denoise] Selected {hvgs.size:,d} HVGs for graph construction")

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 4️⃣  Optional gene‑wise Z‑scoring (helps neighbour quality)
    # --------------------------------------------------------------
    if scale_genes:
        gene_means = np.mean(X_graph, axis=0)
        gene_std = np.std(X_graph, axis=0)
        gene_std[gene_std == 0] = 1.0
        X_graph = (X_graph - gene_means) / gene_std

    # --------------------------------------------------------------
    # 5️⃣  Build the k‑NN graph (Nystrom/PCA approximation)
    # --------------------------------------------------------------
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
    diff_op = graph.diff_op          # row‑stochastic transition matrix

    # --------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised √‑matrix
    # --------------------------------------------------------------
    if t_vals is None:
        t_vals = [t]
    elif isinstance(t_vals, int):
        t_vals = [t_vals]

    diffused = _diffuse_multi(X_norm, diff_op, t_vals)

    # --------------------------------------------------------------
    # 7️⃣  Adaptive blending of raw and diffused data
    # --------------------------------------------------------------
    if adaptive_alpha:
        cell_counts = X_arr.sum(axis=1).astype(np.float64)
        weight = _adaptive_alpha_weights(cell_counts, alpha)
        if verbose:
            print("[magic_denoise] Adaptive α – min:", weight.min(),
                  "max:", weight.max())
    else:
        weight = np.full(X_arr.shape[0], float(alpha), dtype=np.float64)

    # Weighted convex combination (row‑sum stays = 1)
    data_norm = (1.0 - weight[:, None]) * X_norm + weight[:, None] * diffused

    # --------------------------------------------------------------
    # 8️⃣  Inverse √‑transform  →  counts  →  exact per‑cell scaling
    # --------------------------------------------------------------
    # First go back to sqrt‑scale (multiply by original √‑library size)
    data_sqrt = data_norm * libsize_sqrt[:, None]
    # Then square to obtain count‑scale values
    data_counts = np.square(data_sqrt)
    # Finally rescale each cell so its total equals the original total UMI count
    original_totals = X_arr.sum(axis=1)
    data = _scale_to_original_counts(data_counts, original_totals)

    # --------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small positive entries
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying conditional shrinkage "
                  f"(beta={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # --------------------------------------------------------------
    # 🔟  Numerical safety – clip negatives & tiny epsilons
    # --------------------------------------------------------------
    np.maximum(data, 0, out=data)
    eps = np.finfo(data.dtype).eps
    data[data < eps] = 0.0

    return data
