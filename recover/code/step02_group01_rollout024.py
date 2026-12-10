# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark)
# ----------------------------------------------------------------------
#  Author:  <your‑name>
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings

# ----------------------------------------------------------------------
#  Helper utilities
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Return column indices of the n_hvg most variable genes.
    Variance is computed on the row‑normalised data (in the
    transformed space that is used for graph construction).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (each row sums to 1).
    n_hvg : int or None
        Number of HVGs to keep.  If ``None`` or non‑positive the
        full gene set is used.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])
    # variance across cells (float64, ignore NaNs)
    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(data, diff_op, n_iter):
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
        Diffused matrix.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink only very small positive entries while leaving larger entries
    intact.  For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength; larger values compress the smallest numbers
        more aggressively.
    thresh : float, optional (default = 1.0)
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
    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    # keep the larger values unchanged
    out[large_mask] = X[large_mask]
    return out


def _anscombe_transform(X):
    """
    Apply the Anscombe variance‑stabilising transform
    ``A(x) = 2·√(x + 3/8)``.
    """
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe_transform(Y):
    """
    Inverse of the Anscombe transform:
    ``A⁻¹(y) = (y/2)² - 3/8``.
    """
    return (Y / 2.0) ** 2 - 3.0 / 8.0


def _double_normalise(mat, target_row_sum, target_col_sum, n_iter=3):
    """
    Perform a few iterations of Sinkhorn‑style row/column scaling.
    After the first pass the matrix has (approximately) the desired
    row and column totals.  Only a few iterations are needed for the
    modest size of PBMC data.

    Parameters
    ----------
    mat : np.ndarray, shape (n_cells, n_genes)
        Matrix to be scaled (non‑negative).
    target_row_sum : 1‑d array, shape (n_cells,)
        Desired row sums (e.g. original library sizes).
    target_col_sum : 1‑d array, shape (n_genes,)
        Desired column sums (e.g. original gene totals).
    n_iter : int, optional (default = 3)

    Returns
    -------
    np.ndarray
        Scaled matrix (same shape as ``mat``).
    """
    mat = np.asarray(mat, dtype=np.float64, copy=False)
    # avoid division by zero
    eps = 1e-12
    for _ in range(n_iter):
        # column scaling
        col_sum = mat.sum(axis=0)
        col_factor = target_col_sum / (col_sum + eps)
        mat *= col_factor
        # row scaling
        row_sum = mat.sum(axis=1)
        row_factor = target_row_sum / (row_sum + eps)
        mat = (mat.T * row_factor).T
    return mat


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=15,
    t=3,
    n_pca=50,
    decay=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=3000,
    beta_shrink=0.05,
    shrink_thresh=1.0,
    double_normalise=False,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with Anscombe variance‑stabilisation and optional double‑normalisation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, default 15
        Number of nearest neighbours for the graph.
    t : int, default 3
        Number of diffusion steps (diffusion “time”).
    n_pca : int, default 50
        Dimensionality of the PCA subspace used by ``graphtools.Graph``.
    decay : float, default 0.5
        Decay factor for the Gaussian kernel in graph construction.
    knn_max : int or None, default ``knn*3``
        Upper bound on the neighbours examined during graph building.
    random_state : int or None
        Random seed for reproducibility of the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools (max 2 for the competition).
    n_hvg : int or None, default 3000
        Number of highly‑variable genes (by variance) used to build the
        neighbourhood graph.  Set to ``None`` or ``0`` to use all genes.
    beta_shrink : float, default 0.05
        Strength of the small‑value shrinkage (see
        :func:`_shrink_small_values_conditional`).  Set to 0 to disable the
        shrink step completely.
    shrink_thresh : float, default 1.0
        Upper bound for values that are considered “small’’ and thus
        subject to shrinkage.
    double_normalise : bool, default False
        If True, perform a short Sinkhorn‑style row/column scaling after
        inversion of the Anscombe transform.  This aligns the gene‑wise
        and cell‑wise totals to the original data and typically reduces
        the log‑normalised MSE without harming the Poisson loss.
    verbose : bool, default False
        If True, prints basic progress messages.
    **kwargs :
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Basic preprocessing – Anscombe transform + library‑size normalisation
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # raw counts
    if verbose:
        print("[magic_denoise] raw matrix shape:", X_arr.shape)

    # ---- Anscombe variance‑stabilising transform (VST) ----------------
    X_tr = _anscombe_transform(X_arr)

    # ---- Row‑wise library‑size normalisation in the VST space -----
    row_sums_tr = X_tr.sum(axis=1)
    # protect against empty cells
    row_sums_tr_safe = np.maximum(row_sums_tr, 1e-12)
    X_norm = X_tr / row_sums_tr_safe[:, None]

    if verbose:
        print("[magic_denoise] after VST + row‑normalisation – mean row sum ≈",
              np.mean(np.sum(X_norm, axis=1)))

    # ------------------------------------------------------------------
    # 2️⃣  Identify highly‑variable genes for graph construction
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "highly‑variable genes")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph (approximate Nystrom by default)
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
    # 4️⃣  Diffuse the *full* normalised data (not only the HVGs)
    # ------------------------------------------------------------------
    data = X_norm
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 5️⃣  Inverse VST and restore original library scaling (per‑cell)
    # ------------------------------------------------------------------
    # Multiply back by the original VST row sums (undo the row‑normalisation)
    data_tr = data * row_sums_tr_safe[:, None]

    # Inverse Anscombe transform
    denoised = _inverse_anscombe_transform(data_tr)

    # Numerical safety – clip negatives caused by the inversion
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 6️⃣  Optional double‑normalisation to align gene‑ and cell‑totals
    # ------------------------------------------------------------------
    if double_normalise:
        if verbose:
            print("[magic_denoise] performing optional double normalisation")
        # Target row sums = original library sizes (raw counts)
        target_row = X_arr.sum(axis=1)
        # Target column sums = original gene totals (raw counts)
        target_col = X_arr.sum(axis=0)
        denoised = _double_normalise(denoised, target_row, target_col, n_iter=3)

    # ------------------------------------------------------------------
    # 7️⃣  Conditional shrinkage of very small values (optional)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(beta = {}, thresh = {})".format(beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(denoised, beta_shrink,
                                                    shrink_thresh)

    # ------------------------------------------------------------------
    # 8️⃣  Final safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 9️⃣  Return a dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return denoised
