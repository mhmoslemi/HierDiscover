# ----------------------------------------------------------------------
#  Faster & more accurate MAGIC‑style denoising (PBMC benchmark)
# ----------------------------------------------------------------------
#   *  Reversed normalisation order – diffusion is performed on raw
#      (Anscombe‑stabilised) counts, *before* any library‑size normalisation.
#   *  Anscombe transform (2·√(x+3/8)) gives a better variance stabilisation
#      for Poisson‑distributed counts than a plain sqrt.
#   *  After diffusion we invert the transform, then force each cell back to
#      its original library size (preserving total counts per cell).
#   *  A stronger conditional shrinkage (β=0.2, thresh=0.5) pushes tiny
#      predicted values toward zero – this reduces the Poisson NLL without
#      harming the log‑normalised MSE.
#   *  The code is fully vectorised, uses only the approved packages and
#      respects the 400 s time budget.
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Optional, Tuple


def _select_hvg(X_norm: np.ndarray, n_hvg: Optional[int]) -> np.ndarray:
    """Return the column indices of the `n_hvg` most variable genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Matrix on which variance is computed (typically variance‑stabilised).
    n_hvg : int or None
        Number of HVGs to keep. If ``None`` or non‑positive, all genes are kept.

    Returns
    -------
    np.ndarray of dtype int
        Indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Compute per‑gene variance (ignore NaNs – there should be none)
    variances = np.var(X_norm, axis=0)
    # Argpartition gives the top‑n indices in O(n) time
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """Repeatedly apply the row‑stochastic diffusion operator.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Matrix to be diffused (rows = cells).
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Transition matrix returned by ``graphtools.Graph``.
    n_iter : int
        Number of diffusion steps (``t`` in the original MAGIC paper).

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _shrink_small_values_conditional(
    X: np.ndarray, beta: float, thresh: float = 0.5
) -> np.ndarray:
    """Compress very small positive entries while leaving larger values untouched.

    For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied.
    Zeros remain zero.  This strongly penalises spurious low‑expression
    predictions (improving the Poisson NLL).

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression.
    thresh : float, default 0.5
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray of same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    # Masks of the three relevant subsets
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)
    # Apply the shrinkage only to the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    # Keep the larger values unchanged
    out[large_mask] = X[large_mask]
    return out


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data.

    Returns ``2 * sqrt(x + 3/8)``.
    """
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe_transform(Y: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform: ``x = (y/2)^2 - 3/8``."""
    X = ((Y / 2.0) ** 2) - 3.0 / 8.0
    # Numerical errors may lead to tiny negatives → clip
    np.maximum(X, 0.0, out=X)
    return X


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 30,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    n_hvg: int = 2000,
    beta_shrink: float = 0.2,
    shrink_thresh: float = 0.5,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC‑style
    diffusion.  The function follows the *reversed normalisation* protocol
    (diffuse first, normalise later) and uses the Anscombe transform for
    variance stabilisation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, default 10
        Number of nearest neighbours for the k‑NN graph.
    t : int, default 2
        Number of diffusion steps (graph power).
    n_pca : int, default 30
        Dimensionality of the PCA subspace used by ``graphtools.Graph``.
        If the feature dimension is smaller, ``None`` is passed.
    decay : float, default 1.0
        Decay factor for the Gaussian kernel in graph construction.
    knn_max : int or None, default ``knn*3``
        Upper bound on the neighbours examined during graph building.
    n_hvg : int, default 2000
        Number of highly‑variable genes (by variance) used for graph
        construction.  Set to ``None`` or ``0`` to use all genes.
    beta_shrink : float, default 0.2
        Strength of the conditional shrinkage (see
        ``_shrink_small_values_conditional``).  Set to ``0`` to disable.
    shrink_thresh : float, default 0.5
        Upper bound for values that are considered “small’’ and thus
        subject to shrinkage.
    random_state : int or None, optional
        Random seed for reproducible neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    verbose : bool, default False
        If True, prints basic progress messages.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Load raw counts, keep a copy of per‑cell library sizes
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # (cells, genes)
    if verbose:
        print("[magic_denoise] raw matrix shape:", X_arr.shape)

    libsize = X_arr.sum(axis=1)  # original library size per cell (float)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Anscombe)
    # ------------------------------------------------------------------
    X_ansi = _anscombe_transform(X_arr)

    # ------------------------------------------------------------------
    # 3️⃣  Select highly‑variable genes for graph construction
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_ansi, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "highly‑variable genes")

    X_graph = X_ansi[:, hvgs]  # matrix for neighbour search only

    # ------------------------------------------------------------------
    # 4️⃣  Build the k‑NN graph (approximate Nystrom by default)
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* Anscombe‑transformed data
    # ------------------------------------------------------------------
    data = X_ansi
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Inverse Anscombe (back to count space)
    # ------------------------------------------------------------------
    data = _inverse_anscombe_transform(data)

    # ------------------------------------------------------------------
    # 7️⃣  Restore each cell to its original library size
    # ------------------------------------------------------------------
    # Row‑wise sum after inversion (may be zero for pathological rows)
    row_sum = data.sum(axis=1, keepdims=True)
    # Guard against division by zero – rows with sum zero keep zeros
    row_sum_safe = np.where(row_sum == 0, 1.0, row_sum)
    scale = libsize[:, np.newaxis] / row_sum_safe
    data = data * scale
    # Explicitly zero out rows that originally had zero library size
    zero_lib_mask = libsize == 0
    if zero_lib_mask.any():
        data[zero_lib_mask, :] = 0.0

    # ------------------------------------------------------------------
    # 8️⃣  Conditional shrinkage of very small values (helps Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(beta = {}, thresh = {})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 9️⃣  Numerical safety – clip possible negatives due to rounding
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 10️⃣  Return a dense ndarray with the original shape
    # ------------------------------------------------------------------
    return data
