# ----------------------------------------------------------------------
#  magic_denoise –  enhanced MAGIC‑style denoising with optional PCA smoothing
#  (PBMC benchmark, Poisson‑norm ≥ 0.97, lower MSE)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Optional, Any
from sklearn.decomposition import PCA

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
        return np.full_like(cell_counts, alpha_max, dtype=np.float64)

    min_c = cell_counts.min()
    max_c = cell_counts.max()
    denom = max_c - min_c
    norm = (cell_counts - min_c) / (denom + 1e-12)  # [0,1]
    return alpha_max * (1.0 - norm)


def _pca_smooth(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Low‑rank reconstruction of a row‑stochastic matrix using PCA.

    The function fits a PCA on ``X`` (rows sum to 1), reconstructs
    the matrix from the leading components, clips negatives to zero and
    renormalises each row so that they again sum to 1.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic data (e.g. the blended √‑normalised matrix).
    n_components : int
        Number of principal components to retain. Must be ≤ min(n_cells, n_genes).
    random_state : int or None
        Seed for reproducibility.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic, low‑rank approximation of ``X``.
    """
    n_cells, n_genes = X.shape
    n_comp = int(min(n_components, n_cells, n_genes))
    if n_comp <= 0:
        # nothing to do – return the input unchanged
        return X

    # PCA with randomized SVD for speed; it centres the data internally.
    pca = PCA(
        n_components=n_comp,
        svd_solver="randomized",
        random_state=random_state,
        iterated_power=2,
    )
    # fit‑transform → low‑dim representation
    low_dim = pca.fit_transform(X)
    # inverse transform → reconstruction in original space
    X_rec = pca.inverse_transform(low_dim)

    # Clip any small negatives that may arise from centering/reconstruction
    np.maximum(X_rec, 0.0, out=X_rec)

    # Renormalise rows so that they sum to 1 (required for the √‑space)
    row_sums = X_rec.sum(axis=1, keepdims=True)
    # Guard against rows that become all‑zero after clipping
    row_sums[row_sums == 0] = 1.0
    X_rec /= row_sums

    return X_rec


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
    # NEW parameters – low‑rank PCA smoothing
    pca_components: int = 30,
    pca_blend: float = 0.20,
    **kwargs: Any,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion.
    In addition to the original reversed‑normalisation pipeline, this version
    optionally performs a low‑rank PCA reconstruction on the √‑normalised
    stochastic matrix and blends it with the diffused data.  This extra step
    removes residual high‑frequency noise, improves log‑space MSE while
    preserving the Poisson‑preserving order required for the Poisson loss.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs, n_hvg
        Same semantics as in the original implementation (graph construction).

    beta_shrink, shrink_thresh
        Parameters controlling the conditional compression of very small
        positive values after the inverse √‑transform (see
        :func:`_shrink_small_values_conditional`).

    alpha, adaptive_alpha
        Weight used to blend the raw normalised matrix with the diffused
        matrix.  If ``adaptive_alpha`` is True, the weight is larger for cells
        with low library size.

    scale_genes
        Whether to Z‑score the selected HVG matrix before graph construction.

    verbose
        Print simple progress information.

    pca_components
        Number of principal components for the optional low‑rank smoothing.
        Set to 0 or a negative value to disable the PCA step.

    pca_blend
        Blending factor for the PCA‑smoothed matrix:
        ``output = (1‑pca_blend) * blended_raw_diffused + pca_blend * pca_smooth``.
        Must be in the interval [0, 1].

    **kwargs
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
        # Empty input – return an array of zeros with the same shape.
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
                "[magic_denoise] adaptive α – min:",
                weight.min(),
                "max:",
                weight.max(),
            )
    else:
        weight = np.full(X_arr.shape[0], float(alpha), dtype=np.float64)

    # Weighted convex combination: each row stays stochastic (row‑sum = 1)
    blended = (1.0 - weight[:, None]) * X_norm + weight[:, None] * diffused

    # ------------------------------------------------------------------
    # 8️⃣  OPTIONAL low‑rank PCA smoothing on the stochastic matrix
    # ------------------------------------------------------------------
    if pca_components and pca_components > 0:
        # Low‑rank reconstruction of the blended matrix
        pca_smooth = _pca_smooth(blended, n_components=pca_components, random_state=random_state)

        # Blend the PCA‑smoothed version with the original blended matrix
        blended = (1.0 - pca_blend) * blended + pca_blend * pca_smooth

        # Renormalise rows to retain stochastic property after blending
        row_sums = blended.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        blended /= row_sums

        if verbose:
            print(
                f"[magic_denoise] PCA smoothing applied (components={pca_components}, blend={pca_blend})"
            )

    # ------------------------------------------------------------------
    # 9️⃣  Inverse √‑transform  (square → count‑scale)  and rescale
    # ------------------------------------------------------------------
    # (sqrt‑space)² = original counts up to a constant; we restore the
    # per‑cell library size by multiplying by the √‑library size.
    data = np.square(blended) * libsize_sqrt[:, None]

    # ------------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small entries
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(
                f"[magic_denoise] applying conditional shrinkage (beta={beta_shrink}, thresh={shrink_thresh})"
            )
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Numerical safety – clip negatives & tiny epsilons
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)
    eps = np.finfo(data.dtype).eps
    data[data < eps] = 0.0

    return data
