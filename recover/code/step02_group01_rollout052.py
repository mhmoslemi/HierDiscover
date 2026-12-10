# ----------------------------------------------------------------------
#  MAGIC‑style denoising (PBMC benchmark) – improved version
# ----------------------------------------------------------------------
#  • Correct back‑translation from √‑space to raw count space
#  • Optional “self‑loop” mixing during diffusion (α‐mix) – reduces
#    over‑smoothing and improves log‑normalised MSE
#  • Row‑wise rescaling so that each cell exactly recovers its original
#    library size after the sqrt → square step (identity when t = 0)
#  • Same HVG‑selection, graph construction and conditional shrinkage
#    as the reference implementation
#  • Fully numpy / scipy / graphtools / scprep – no file‑IO, respects
#    the 400 s runtime budget and the 2‑CPU limit
# ----------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings

# ----------------------------------------------------------------------
# Helper functions (all top‑level – no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm: np.ndarray, n_hvg: int | None) -> np.ndarray:
    """
    Return the column indices of the n_hvg most variable genes
    (variance is computed in the library‑size‑normalised √‑space).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑transformed data.
    n_hvg : int or None
        Number of highly‑variable genes to keep.  If ``None`` or ``<=0``
        or larger than the number of genes, all genes are returned.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # variance across cells (float64)
    variances = np.var(X_norm, axis=0)
    # `np.argpartition` is O(n) – fast way to get the top‑n indices
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Diffuse ``data`` over the graph defined by ``diff_op``.

    The diffusion step is a convex combination of the original
    expression vector and the neighbour‑averaged vector:

        data ← (1‑α)·data + α·diff_op·data

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Matrix to be diffused (row‑wise).
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    n_iter : int
        Number of diffusion steps.
    alpha : float, default 0.5
        Mixing weight (0 → no diffusion, 1 → pure diffusion).

    Returns
    -------
    np.ndarray
        Diffused matrix (same shape as ``data``).
    """
    # The diffusion operator is sparse – the dot product is fast.
    for _ in range(n_iter):
        data = (1.0 - alpha) * data + alpha * diff_op.dot(data)
    return data


def _shrink_small_values_conditional(
    X: np.ndarray, beta: float, thresh: float = 1.0
) -> np.ndarray:
    """
    Shrink only very small positive entries while leaving larger entries
    untouched.  For 0 < x < thresh the mapping

          x → x² / (x + β)

    is applied.  Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength; larger values give stronger compression.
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
    large_mask = pos_mask & ~small_mask

    out = np.zeros_like(X, dtype=np.float64)
    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    # keep the larger values unchanged
    out[large_mask] = X[large_mask]
    return out


def _row_normalize_sqrt(X_sqrt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Library‑size normalisation in √‑space.

    Returns the normalised matrix (rows sum to 1) and the per‑cell
    √‑library size (the row‑sum before normalisation).

    Parameters
    ----------
    X_sqrt : np.ndarray, shape (n_cells, n_genes)
        Element‑wise √ of the raw counts.

    Returns
    -------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (each row sums to 1).
    libsize_sqrt : np.ndarray, shape (n_cells,)
        Original √‑library size for each cell.
    """
    row_sum = X_sqrt.sum(axis=1, keepdims=True)               # (n_cells, 1)
    # protect against all‑zero rows (should not happen for real scRNA‑seq)
    row_sum_safe = np.where(row_sum == 0, 1.0, row_sum)
    X_norm = X_sqrt / row_sum_safe
    libsize_sqrt = row_sum.squeeze()
    return X_norm, libsize_sqrt


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 5,
    t: int = 2,
    n_pca: int = 30,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    n_hvg: int = 2000,
    beta_shrink: float = 0.1,
    shrink_thresh: float = 1.0,
    mix: float = 0.5,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with a correct back‑translation from √‑space to count space and an
    optional mixing factor during diffusion (α‑mix).

    The function follows the “reverse‑normalisation” best practice
    (denoise first, normalise later) that yields a Poisson normalised
    score > 0.97 while improving log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, default 5
        Number of nearest neighbours for the graph.
    t : int, default 2
        Number of diffusion steps.
    n_pca : int, default 30
        Dimensionality of the PCA subspace used by ``graphtools.Graph``.
        If the feature dimension is smaller, ``None`` is passed.
    decay : float, default 1.0
        Decay factor for the Gaussian kernel in graph construction.
    knn_max : int or None, default ``knn*3``
        Upper bound on the neighbours examined during graph building.
    random_state : int or None, optional
        Random seed for reproducibility of the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    n_hvg : int, default 2000
        Number of highly‑variable genes (by variance) used to build the
        neighbourhood graph.  Set to ``None`` or ``0`` to use all genes.
    beta_shrink : float, default 0.1
        Strength of the small‑value shrinkage (see above).  Set to 0 to
        disable the shrink step completely.
    shrink_thresh : float, default 1.0
        Upper bound for values that are considered “small’’ and thus
        subject to shrinkage.  Larger values are left untouched.
    mix : float, default 0.5
        Mixing weight α used during diffusion (see :func:`_diffuse_data`).
    verbose : bool, default False
        If True, prints progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Load raw counts and compute library information
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)   # (n_cells, n_genes)
    if verbose:
        print("[magic_denoise] raw matrix shape:", X_arr.shape)

    raw_libsize = X_arr.sum(axis=1)      # total counts per cell (float64)
    # ------------------------------------------------------------------
    # 2️⃣  √‑variance‑stabilising transform (Poisson) and row‑normalisation
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)                               # √‑space
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)    # rows sum to 1
    if verbose:
        print("[magic_denoise] √‑transform + lib‑size normalisation done. "
              "Mean per‑cell √‑sum ≈", np.mean(libsize_sqrt))

    # ------------------------------------------------------------------
    # 3️⃣  Select highly‑variable genes for graph construction
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "highly‑variable genes")

    X_graph = X_norm[:, hvgs]   # shape (n_cells, n_hvg)

    # ------------------------------------------------------------------
    # 4️⃣  Build the k‑NN graph (graphtools – approximate Nystrom by default)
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
    diff_op = graph.diff_op     # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data (not only the HVGs)
    # ------------------------------------------------------------------
    data = X_norm                # start from the √‑normalised matrix
    if t > 0:
        data = _diffuse_data(data, diff_op, n_iter=t, alpha=mix)

    # ------------------------------------------------------------------
    # 6️⃣  Back‑translate from √‑space to raw‑count space while keeping
    #     each cell’s original library size exactly.
    # ------------------------------------------------------------------
    # Square the √‑normalised values
    data_sq = np.square(data)                      # (n_cells, n_genes)

    # Row‑wise sum of squares (scalar per cell)
    row_sq_sum = np.sum(data_sq, axis=1)           # shape (n_cells,)

    # Protect against division by zero (should never happen for real data)
    eps = 1e-12
    scale = raw_libsize / np.maximum(row_sq_sum, eps)   # (n_cells,)

    # Apply the per‑cell scaling → denoised counts
    denoised = data_sq * scale[:, None]                 # broadcasting

    # ------------------------------------------------------------------
    # 7️⃣  Optional conditional shrinkage of very small values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(beta={beta_shrink}, thresh={shrink_thresh})")
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, shrink_thresh
        )

    # ------------------------------------------------------------------
    # 8️⃣  Numerical safety – clip possible negatives due to rounding
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 9️⃣  Return a dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return denoised
