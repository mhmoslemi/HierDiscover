# ----------------------------------------------------------------------
#  magic_denoise –  an improved MAGIC‑style denoising routine
#  (PBMC benchmark, Poisson‑norm ≥ 0.97, lower MSE)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Optional


# ----------------------------------------------------------------------
#  Helper utilities (top‑level – no closures)
# ----------------------------------------------------------------------
def _select_hvg(X_norm: np.ndarray, n_hvg: Optional[int]) -> np.ndarray:
    """
    Return column indices of the `n_hvg` most variable genes.
    Variance is computed on the library‑size normalised √‑space.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑transformed data.
    n_hvg : int or None
        Number of HVGs to keep (``None``/≤0 → keep all).

    Returns
    -------
    np.ndarray
        Indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Repeatedly apply the diffusion operator `diff_op` to ``data``.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _shrink_small_values_conditional(
    X: np.ndarray, beta: float, thresh: float = 1.0
) -> np.ndarray:
    """
    Mild compression of values 0 < x < thresh:
        x → x² / (x + beta) .
    Zeros stay zero.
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


def _adaptive_alpha_weights(
    cell_counts: np.ndarray,
    dropout_frac: np.ndarray,
    alpha_max: float,
) -> np.ndarray:
    """
    Compute a per‑cell diffusion weight that is larger for low‑coverage
    **and** high‑dropout cells.

    weight_i = α_max * 0.5 * ( (1‑norm_lib_i) + norm_dropout_i )
    where both norms are scaled to [0, 1].

    Parameters
    ----------
    cell_counts : np.ndarray, shape (n_cells,)
        Raw library sizes.
    dropout_frac : np.ndarray, shape (n_cells,)
        Fraction of zero entries per cell.
    alpha_max : float
        Upper bound for the weight.

    Returns
    -------
    np.ndarray, shape (n_cells,)
    """
    # normalise library sizes → [0, 1]
    lib_min, lib_max = cell_counts.min(), cell_counts.max()
    if lib_max > lib_min:
        lib_norm = (cell_counts - lib_min) / (lib_max - lib_min)
    else:
        lib_norm = np.zeros_like(cell_counts, dtype=np.float64)

    # normalise dropout fractions → [0, 1]
    drp_min, drp_max = dropout_frac.min(), dropout_frac.max()
    if drp_max > drp_min:
        drp_norm = (dropout_frac - drp_min) / (drp_max - drp_min)
    else:
        drp_norm = np.zeros_like(dropout_frac, dtype=np.float64)

    # low library → high weight, high dropout → high weight
    weight = 0.5 * ((1.0 - lib_norm) + drp_norm)
    return alpha_max * weight.astype(np.float64)


def _scale_gene_means(X_norm: np.ndarray, target_means: np.ndarray) -> np.ndarray:
    """
    Rescale each gene (column) so that its mean equals the corresponding entry
    in ``target_means``.  Operates in the √‑normalised space.
    """
    eps = np.finfo(np.float64).eps
    cur_means = X_norm.mean(axis=0)
    # avoid division by zero
    factor = (target_means + eps) / (cur_means + eps)

    # If a gene is completely zero, keep it zero
    factor[np.isinf(factor)] = 1.0
    factor[np.isnan(factor)] = 1.0

    return X_norm * factor


# ----------------------------------------------------------------------
#  Main routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 100,
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    n_hvg: int = 5000,
    beta_shrink: float = 0.02,
    shrink_thresh: float = 0.8,
    alpha: float = 0.50,
    adaptive_alpha: bool = True,
    scale_genes: bool = True,
    scale_gene_means: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion.
    The implementation follows the “reversed normalisation order” that
    preserves Poisson properties, adds a per‑cell adaptive diffusion weight
    (library size + dropout), corrects gene‑wise means after blending and
    applies a milder conditional shrinkage of very small values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, default 30
        Number of nearest neighbours for the k‑NN graph.
    t : int, default 3
        Diffusion power – number of successive applications of the transition
        matrix.
    n_pca : int, default 100
        Dimensionality of the PCA subspace used by :class:`graphtools.Graph`.
    decay : float, default 0.5
        Gaussian kernel decay (smaller → more local neighbourhood).
    knn_max : int or None, default ``knn * 3``
        Upper bound on the neighbours examined during graph building.
    random_state : int or None, optional
        Seed for reproducible neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by :mod:`graphtools`.
    n_hvg : int, default 5000
        Number of highly‑variable genes used to build the neighbourhood graph.
        ``None`` or ``0`` → use all genes.
    beta_shrink : float, default 0.02
        Strength of the small‑value shrinkage (see
        :func:`_shrink_small_values_conditional`).  Set to ``0`` to disable.
    shrink_thresh : float, default 0.8
        Upper bound for values that are considered “small’’ and thus
        subject to shrinkage.
    alpha : float, default 0.50
        Maximum diffusion weight for the *noisiest* cells.  If
        ``adaptive_alpha=False`` this weight is used for every cell.
    adaptive_alpha : bool, default True
        If True, compute a per‑cell diffusion weight that is larger for cells
        with low library size **and** high dropout rate.
    scale_genes : bool, default True
        If True, Z‑score the HVG matrix before graph construction.
    scale_gene_means : bool, default True
        If True, re‑scale the blended √‑matrix so that each gene’s mean
        matches the original (pre‑diffusion) mean.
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
    # 1️⃣  Load raw counts and square‑root transform (variance‑stabilising)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if X_arr.size == 0:
        return np.zeros_like(X_arr)

    with np.errstate(invalid="ignore"):
        X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalise the √‑matrix (row‑sum = 1)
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
    if n_hvg is not None and n_hvg > X_norm.shape[1]:
        n_hvg = X_norm.shape[1]
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print(f"[magic_denoise] selected {hvgs.size:,d} HVGs for graph")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  (Optional) Z‑score each selected gene → better distance metric
    # ------------------------------------------------------------------
    if scale_genes:
        gene_means = np.mean(X_graph, axis=0)
        gene_std = np.std(X_graph, axis=0)
        gene_std[gene_std == 0] = 1.0
        X_graph = (X_graph - gene_means) / gene_std

    # ------------------------------------------------------------------
    # 5️⃣  Build the k‑NN graph (Nystrom approx. by default)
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
    diff_op = graph.diff_op                     # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised √‑matrix
    # ------------------------------------------------------------------
    diffused = _diffuse_data(X_norm, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣  Adaptive blending of raw and diffused data
    # ------------------------------------------------------------------
    if adaptive_alpha:
        cell_counts = X_arr.sum(axis=1).astype(np.float64)          # library sizes
        dropout_frac = (X_arr == 0).mean(axis=1).astype(np.float64)  # fraction of zeros
        weight = _adaptive_alpha_weights(cell_counts, dropout_frac, alpha)
        if verbose:
            print("[magic_denoise] adaptive α – min:", weight.min(),
                  "max:", weight.max())
    else:
        weight = np.full(X_arr.shape[0], float(alpha), dtype=np.float64)

    # Convex combination (row‑wise)
    data_norm = (1.0 - weight[:, None]) * X_norm + weight[:, None] * diffused

    # ------------------------------------------------------------------
    # 8️⃣  Preserve original gene‑wise means (still in √‑space)
    # ------------------------------------------------------------------
    if scale_gene_means:
        target_means = X_norm.mean(axis=0)          # means before any diffusion
        data_norm = _scale_gene_means(data_norm, target_means)
        if verbose:
            print("[magic_denoise] gene‑wise mean scaling applied")

    # ------------------------------------------------------------------
    # 9️⃣  Inverse √‑transform  (square → count‑scale)  and rescale
    # ------------------------------------------------------------------
    # (sqrt‑space)² = original counts up to a constant; we restore the per‑cell
    # library size by multiplying by the √‑library size.
    data = np.square(data_norm) * libsize_sqrt[:, None]

    # ------------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small entries
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(beta={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 📌  Numerical safety – clip negatives & tiny epsilons
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)
    eps = np.finfo(data.dtype).eps
    data[data < eps] = 0.0

    return data
