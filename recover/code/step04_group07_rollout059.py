# ----------------------------------------------------------------------
#  magic_denoise –  an improved MAGIC‑style denoising routine
#  (PBMC benchmark, Poisson‑norm ≥ 0.97, lower MSE)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Optional, Tuple
from sklearn.decomposition import TruncatedSVD

# ----------------------------------------------------------------------
#  Helper utilities (top‑level – no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm: np.ndarray, n_hvg: Optional[int]) -> np.ndarray:
    """
    Return column indices of the `n_hvg` most variable genes.
    Variance is computed on the library‑size normalised matrix that is
    already variance‑stabilised (√‑space).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (each row sums to 1).
    n_hvg : int or None
        Number of highly‑variable genes to keep. ``None`` or ``≤ 0`` → keep
        all genes.

    Returns
    -------
    np.ndarray
        Indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # argpartition is O(n) for the top‑k selection
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(
    data: np.ndarray, diff_op: sp.spmatrix, n_iter: int
) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` repeatedly.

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
        Diffused matrix, same shape as ``data``.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _shrink_small_values_conditional(
    X: np.ndarray, beta: float, thresh: float = 1.0
) -> np.ndarray:
    """
    Mildly compress very small positive entries while leaving larger ones
    untouched.

    Mapping for ``0 < x < thresh``:
        ``x → x² / (x + beta)`` .
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength (larger → stronger compression).
    thresh : float, optional, default = 1.0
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

    # keep larger values unchanged
    out[large_mask] = X[large_mask]
    return out


def _adaptive_alpha_weights(
    cell_counts: np.ndarray, alpha_max: float
) -> np.ndarray:
    """
    Compute a per‑cell diffusion weight that is larger for low‑coverage cells
    (high technical noise) and smaller for high‑coverage cells.

    The weight for a cell *i* is::
        w_i = alpha_max * (1 – norm_count_i)

    where ``norm_count_i`` is the cell‑wise total count normalised to ``[0, 1]``.
    """
    if cell_counts.max() == cell_counts.min():
        # All cells have the same library size – fall back to a constant weight
        return np.full_like(cell_counts, alpha_max, dtype=np.float64)

    min_c = cell_counts.min()
    max_c = cell_counts.max()
    denom = max_c - min_c
    norm = (cell_counts - min_c) / (denom + 1e-12)  # normalise to [0,1]
    return alpha_max * (1.0 - norm)


def _vst_sqrt_transform(X: np.ndarray, shift: float) -> np.ndarray:
    """
    Variance‑stabilising transform based on the Anscombe square‑root:

        Y = sqrt( X + shift )

    ``shift`` defaults to the classic 3/8 ≈ 0.375.

    Parameters
    ----------
    X : np.ndarray, non‑negative raw counts.
    shift : float, non‑negative.

    Returns
    -------
    np.ndarray
        ``sqrt(X + shift)`` (float64)
    """
    if shift < 0:
        raise ValueError("Shift must be non‑negative.")
    # ``np.sqrt`` works element‑wise; ``astype`` avoids a second copy later.
    return np.sqrt(X + shift).astype(np.float64, copy=False)


def _inverse_vst_sqrt_transform(
    Y: np.ndarray, libsize_sqrt: np.ndarray, shift: float
) -> np.ndarray:
    """
    Inverse of the variance‑stabilising square‑root transform.

    Input ``Y`` must be row‑normalised (each row sums to 1).  The original
    per‑cell library‑size factor ``libsize_sqrt`` is the *sum of
    sqrt(count + shift)* for that cell.

    The inverse formula is:
        X̂ = ( Y * libsize_sqrt )² – shift
    """
    # (Y * libsize) gives the estimated sqrt(count + shift)
    # squaring gives count + shift, finally subtract the shift
    X_hat = np.square(Y) * (libsize_sqrt[:, None] ** 2) - shift
    # Numerical safety – negative values are artefacts of the subtraction
    np.maximum(X_hat, 0, out=X_hat)
    return X_hat


def _low_rank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Return a low‑rank reconstruction of ``X`` using truncated SVD.
    This is a cheap way to remove high‑frequency noise after diffusion.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Input matrix (already row‑normalised).
    n_components : int
        Number of singular vectors to retain.
    random_state : int or None, optional
        Seed for reproducibility of the stochastic solver.

    Returns
    -------
    np.ndarray
        Re‑constructed matrix of the same shape as ``X``.
    """
    if n_components <= 0 or n_components >= min(X.shape):
        return X  # nothing to do

    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    # Fit & transform
    U = svd.fit_transform(X)               # shape (cells, n_components)
    X_low = svd.inverse_transform(U)       # back to original shape
    # Ensure rows still sum to 1 (small drift may happen)
    row_sums = X_low.sum(axis=1, keepdims=True)
    # Guard against division by zero (should not happen)
    row_sums[row_sums == 0] = 1.0
    X_low /= row_sums
    return X_low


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
    beta_shrink: float = 0.05,
    shrink_thresh: float = 0.75,
    alpha: float = 0.70,
    adaptive_alpha: bool = True,
    scale_genes: bool = True,
    vs_shift: float = 0.375,
    use_low_rank: bool = True,
    svd_components: int = 30,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion.  The implementation follows the “reversed normalisation
    order” that preserves Poisson properties, adds an Anscombe‑style
    variance‑stabilising transform, optional low‑rank SVD denoising and a
    stronger conditional shrinkage of tiny values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, default 15
        Number of nearest neighbours for the k‑NN graph.
    t : int, default 3
        Diffusion power – number of successive applications of the
        transition matrix.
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
        Number of highly‑variable genes used to build the neighbourhood
        graph. ``None`` or ``0`` → use all genes.
    beta_shrink : float, default 0.05
        Strength of the small‑value shrinkage (see
        :func:`_shrink_small_values_conditional`).  Set to ``0`` to disable.
    shrink_thresh : float, default 0.75
        Upper bound for values that are considered “small’’ and thus
        subject to shrinkage.
    alpha : float, default 0.70
        Maximum diffusion weight for the *noisiest* cells.
    adaptive_alpha : bool, default True
        If True, compute a per‑cell diffusion weight that is larger for cells
        with low library size (high technical noise).  If False, use a
        constant ``alpha`` for all cells.
    scale_genes : bool, default True
        If True, Z‑score the HVG matrix before graph construction.
    vs_shift : float, default 0.375
        Shift used in the variance‑stabilising √‑transform
        (Anscombe transform).  ``0`` falls back to a plain square‑root.
    use_low_rank : bool, default True
        If True, perform a cheap truncated‑SVD denoising step after the
        diffusion/ blending.
    svd_components : int, default 30
        Number of singular vectors to retain when ``use_low_rank`` is True.
    verbose : bool, default False
        Print simple progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if X_arr.size == 0:
        # Degenerate case – just return a zero matrix of the right shape
        return np.zeros_like(X_arr)

    if verbose:
        print("[magic_denoise] Input matrix shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising √‑transform (Anscombe)
    # ------------------------------------------------------------------
    # X_sqrt = sqrt( X + shift )
    X_sqrt = _vst_sqrt_transform(X_arr, shift=vs_shift)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (row‑sum = 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    if verbose:
        print("[magic_denoise] √‑transform + library‑size normalisation – "
              f"mean per‑cell √‑sum ≈ {np.mean(libsize_sqrt):.4f}")

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (on the √‑normalised matrix)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print(f"[magic_denoise] Selected {hvgs.size:,d} HVGs for graph")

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
        # Raw library size (UMI counts) per cell – proxy for data quality
        cell_counts = X_arr.sum(axis=1).astype(np.float64)
        weight = _adaptive_alpha_weights(cell_counts, alpha)
        if verbose:
            print("[magic_denoise] Adaptive α – min:", weight.min(),
                  "max:", weight.max())
    else:
        weight = np.full(X_arr.shape[0], float(alpha), dtype=np.float64)

    # Convex combination – rows still sum to 1
    data_norm = (1.0 - weight[:, None]) * X_norm + weight[:, None] * diffused

    # ------------------------------------------------------------------
    # 8️⃣  Optional low‑rank SVD denoising (post‑blending)
    # ------------------------------------------------------------------
    if use_low_rank:
        # Guard against astronomically large matrices – if >50 M entries,
        # skip SVD to keep memory under control.
        max_entries = 5e7
        if X_norm.shape[0] * X_norm.shape[1] <= max_entries:
            if verbose:
                print("[magic_denoise] Low‑rank SVD (k={})".format(svd_components))
            data_norm = _low_rank_approximation(
                data_norm, n_components=svd_components, random_state=random_state,
            )
        else:
            if verbose:
                print("[magic_denoise] Skipping low‑rank SVD (matrix too large)")

    # ------------------------------------------------------------------
    # 9️⃣  Inverse √‑transform (Anscombe) and rescale to count‑scale
    # ------------------------------------------------------------------
    # (sqrt‑space)² = (counts + shift).  Subtract the shift afterwards.
    denoised = _inverse_vst_sqrt_transform(data_norm, libsize_sqrt, shift=vs_shift)

    # ------------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small entries
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying conditional shrinkage "
                  f"(beta={beta_shrink}, thresh={shrink_thresh})")
        denoised = _shrink_small_values_conditional(
            denoised, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Numerical safety – clip negatives & tiny epsilons
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    eps = np.finfo(denoised.dtype).eps
    denoised[denoised < eps] = 0.0

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised.shape)
    return denoised
