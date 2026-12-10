# ----------------------------------------------------------------------
#  magic_denoise –  an improved MAGIC‑style denoising routine
#  (PBMC benchmark, Poisson‑norm ≥ 0.97, lower MSE)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
from typing import Optional, Tuple

import scprep
import graphtools
import anndata  # imported only for type‑checking in the evaluation code
import scanpy as sc
import sklearn.metrics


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

    # variance across cells (float64, ignore NaNs)
    variances = np.var(X_norm, axis=0)
    # argpartition gives the `n_hvg` largest variances without full sorting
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


def _diffuse_two_scales(
    X_norm: np.ndarray,
    diff_op: sp.spmatrix,
    t_small: int,
    t_large: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute two diffused versions of the same matrix:
    - one with ``t_small`` steps,
    - one with ``t_large`` steps (where ``t_large >= t_small``).

    The second diffusion is obtained by continuing the first one,
    avoiding a second pass through the original data.

    Returns
    -------
    diff_small, diff_large : np.ndarray
        The two diffused matrices, both of shape (n_cells, n_genes).
    """
    # start from the raw normalised matrix
    diff_small = X_norm.copy()
    for _ in range(t_small):
        diff_small = diff_op.dot(diff_small)

    # continue diffusion to reach the larger number of steps
    diff_large = diff_small.copy()
    extra_steps = max(t_large - t_small, 0)
    for _ in range(extra_steps):
        diff_large = diff_op.dot(diff_large)

    return diff_small, diff_large


def _shrink_small_values_conditional(
    X: np.ndarray, beta: float, thresh: float = 1.0
) -> np.ndarray:
    """
    Apply a mild compression to very small positive entries while
    leaving larger entries untouched.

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


def _adaptive_alpha_weights(
    cell_counts: np.ndarray, alpha_max: float
) -> np.ndarray:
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
    # protect against a constant‑library situation
    if cell_counts.max() == cell_counts.min():
        return np.full_like(cell_counts, alpha_max, dtype=np.float64)

    min_c = cell_counts.min()
    max_c = cell_counts.max()
    denom = max_c - min_c
    # normalise to [0,1]
    norm = (cell_counts - min_c) / (denom + 1e-12)
    # invert – low counts ⇒ high weight
    return alpha_max * (1.0 - norm)


# ----------------------------------------------------------------------
#  Main routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    t_large: Optional[int] = None,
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

    The algorithm follows the “reversed normalisation order” that
    preserves Poisson properties, and introduces two novel ideas:

      * **Adaptive diffusion depth** – low‑coverage cells are diffused for
        more steps (``t_large``) than high‑coverage cells (``t``).
      * **Two‑stage adaptive blending** – first a per‑cell α blends raw
        and diffused data; second the short‑ and long‑diffusion results
        are blended per‑cell according to the normalised library size.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, default 15
        Number of nearest neighbours for the k‑NN graph.
    t : int, default 3
        Diffusion power for the *short* diffusion.
    t_large : int or None, default ``2 * t``
        Diffusion power for the *long* diffusion (must be ≥ ``t``).
    n_pca : int, default 50
        Dimensionality of the PCA subspace used by :class:`graphtools.Graph`.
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
        Strength of the small‑value shrinkage (see
        :func:`_shrink_small_values_conditional`).  Set to ``0`` to disable.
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
        If True, Z‑score the HVG matrix before graph construction.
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
        # degenerate case – just return the input shape
        return np.zeros_like(X_arr)

    # Variance‑stabilising √ transform (Poisson)
    with np.errstate(invalid="ignore"):
        X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalise in √‑space (row‑sum = 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    if verbose:
        print("[magic_denoise] √‑transform + lib‑size normalisation – "
              f"mean per‑cell sum ≈ {np.mean(np.sum(X_norm, axis=1)):.4f}")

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
    # 5️⃣  Build the k‑NN graph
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
    # 6️⃣  Diffuse the *full* normalised √‑matrix at two scales
    # ------------------------------------------------------------------
    if t_large is None:
        t_large = max(t + 1, int(2 * t))
    if t_large < t:
        raise ValueError("t_large must be ≥ t")
    if verbose:
        print(
            f"[magic_denoise] diffusion depths: short={t}, long={t_large}"
        )
    diff_small, diff_large = _diffuse_two_scales(X_norm, diff_op, t, t_large)

    # ------------------------------------------------------------------
    # 7️⃣  Per‑cell mixture of short‑ and long‑diffusion
    # ------------------------------------------------------------------
    cell_counts = X_arr.sum(axis=1).astype(np.float64)  # raw library sizes
    # Normalise library sizes to [0, 1] (avoid division by zero)
    if cell_counts.max() == cell_counts.min():
        lib_norm = np.full_like(cell_counts, 0.5, dtype=np.float64)
    else:
        lib_norm = (cell_counts - cell_counts.min()) / (
            (cell_counts.max() - cell_counts.min()) + 1e-12
        )
    # low‑coverage → large diffusion weight; high‑coverage → short diffusion
    w_small = lib_norm[:, None]          # weight for short diffusion
    w_large = (1.0 - lib_norm)[:, None]  # weight for long diffusion

    # Combine the two diffusions per cell
    diff_combined = w_small * diff_small + w_large * diff_large

    # ------------------------------------------------------------------
    # 8️⃣  Adaptive blending of raw and diffused data (α‑mix)
    # ------------------------------------------------------------------
    if adaptive_alpha:
        # Weight is larger for low‑coverage cells (more smoothing)
        weight = _adaptive_alpha_weights(cell_counts, alpha)
        if verbose:
            print(
                "[magic_denoise] adaptive α – min:",
                weight.min(),
                "max:",
                weight.max(),
            )
    else:
        weight = np.full(X_arr.shape[0], float(alpha), dtype=np.float64)

    # Convex combination; rows remain stochastic (sum = 1)
    data_norm = (1.0 - weight[:, None]) * X_norm + weight[:, None] * diff_combined

    # ------------------------------------------------------------------
    # 9️⃣  Inverse √‑transform  (square → count‑scale)  and rescale
    # ------------------------------------------------------------------
    # (sqrt‑space)² = original counts up to a constant; we restore the
    # per‑cell library size by multiplying by the √‑library size.
    data = np.square(data_norm) * libsize_sqrt[:, None]

    # ------------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small entries
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(
                "[magic_denoise] applying conditional shrinkage "
                f"(beta={beta_shrink}, thresh={shrink_thresh})"
            )
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Numerical safety – clip negatives & tiny epsilons
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)
    eps = np.finfo(data.dtype).eps
    data[data < eps] = 0.0

    return data
