# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoising (PBMC benchmark)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.metrics import mean_squared_error  # only for type checking – not used here


def _select_hvg(X_norm: np.ndarray, n_hvg: int) -> np.ndarray:
    """
    Return the column indices of the `n_hvg` most variable genes
    (based on variance in the library‑size‑normalised √‑space).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑transformed data.
    n_hvg : int
        Number of highly‑variable genes to keep.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        # keep everything
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # use argpartition for speed – we only need the top‑n indices
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _shrink_small_values_conditional(
    X: np.ndarray, beta: float, thresh: float = 1.0
) -> np.ndarray:
    """
    Compress very small positive entries while leaving larger ones untouched.
    For 0 < x < `thresh` the mapping `x → x²/(x+β)` is applied; zeros stay zero.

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

    # masks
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


def _diffuse_data(
    data: np.ndarray, diff_op: sp.spmatrix, n_iter: int
) -> np.ndarray:
    """
    Apply a diffusion operator repeatedly.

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
        Diffused data (same shape as ``data``).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 3,
    n_pca: int = 30,
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    n_hvg: int = 3000,
    beta_shrink: float = 0.1,
    shrink_thresh: float = 1.0,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with an improved graph construction and a conditional shrinkage step.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, default 10
        Number of nearest neighbours for the graph.
    t : int, default 3
        Diffusion power (how many times the transition matrix is applied).
    n_pca : int, default 30
        Number of PCA components used by ``graphtools.Graph``.
        If the feature dimension is smaller, ``None`` is passed.
    decay : float, default 1.0
        Decay factor for the Gaussian kernel in graph construction.
    knn_max : int | None, default ``knn*3``
        Upper bound on the neighbours examined during graph building.
    random_state : int | None, optional
        Random seed for reproducibility of the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    n_hvg : int, default 3000
        Number of highly‑variable genes (by variance) used to build the
        neighbourhood graph.  Set to ``None`` or ``0`` to use all genes.
    beta_shrink : float, default 0.1
        Strength of the small‑value shrinkage (see below).  Set to 0 to
        disable the shrink step completely.
    shrink_thresh : float, default 1.0
        Upper bound for values that are considered “small’’ and thus
        subject to shrinkage.  Larger values are left untouched.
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
    # 1️⃣  Basic preprocessing – √‑transform & library‑size normalisation
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # raw counts
    if verbose:
        print("[magic_denoise] raw matrix shape:", X_arr.shape)

    # √‑variance‑stabilising transform (Poisson)
    X_sqrt = np.sqrt(X_arr)

    # Row‑wise library size in the √‑space (sum of sqrt counts per cell)
    libsize_sqrt = X_sqrt.sum(axis=1)  # shape (n_cells,)

    # Normalise each cell to sum = 1 (operates in the √‑space)
    # avoid division by zero for empty cells
    nonzero = libsize_sqrt > 0
    X_norm = np.zeros_like(X_sqrt, dtype=np.float64)
    X_norm[nonzero] = X_sqrt[nonzero] / libsize_sqrt[nonzero, None]

    if verbose:
        print(
            "[magic_denoise] after √ + lib‑size normalisation – "
            "mean per‑cell sum ≈",
            np.mean(np.sum(X_norm, axis=1)),
        )

    # ------------------------------------------------------------------
    # 2️⃣  Identify highly‑variable genes for graph construction
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "highly‑variable genes")

    # Sub‑matrix that defines the neighbourhood graph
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
    # ------------------------------------------------------------------
    # 4️⃣  Diffuse the *full* normalised data (not only the HVGs)
    # ------------------------------------------------------------------
    if t > 0:
        # Prefer the high‑level continuous‑time diffusion if available
        if hasattr(graph, "diffuse"):
            try:
                # The `diffuse` method accepts the data matrix directly.
                diffused = graph.diffuse(X_norm, t=t)
            except TypeError:
                # Older versions: `diffuse` takes only `t`
                diffused = graph.diffuse(t=t).dot(X_norm)
        else:
            # Fall back to simple repeated multiplication
            diff_op = graph.diff_op
            diffused = _diffuse_data(X_norm, diff_op, t)
    else:
        diffused = X_norm

    # ------------------------------------------------------------------
    # 5️⃣  (Optional) Re‑normalise rows *after* diffusion but *before* the
    #      inverse √‑transform.  This removes any tiny drift in the
    #      total mass caused by the shrink step that follows.
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] row‑sum before inverse‑sqrt :", np.mean(np.sum(diffused, axis=1)))
    # Normalise rows to 1 – cheap and numerically stable
    row_sums = diffused.sum(axis=1, keepdims=True)
    # protect against zero rows (should not happen after diffusion)
    row_sums[row_sums == 0] = 1.0
    diffused /= row_sums

    # ------------------------------------------------------------------
    # 6️⃣  Inverse √‑transform and restore the original library scaling
    # ------------------------------------------------------------------
    # square in the √‑space → something on the count‑scale (up to a constant)
    diffused_sq = np.square(diffused)

    # Multiply by the original √‑library size (this is the “reverse‑normalisation”
    # used in the reference MAGIC impl that satisfied the Poisson hard‑constraint)
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        diffused_sq, libsize_sqrt, axis=0
    )

    # ------------------------------------------------------------------
    # 7️⃣  Conditional shrinkage of very small values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(
                "[magic_denoise] applying conditional shrinkage "
                "(beta = {}, thresh = {})".format(beta_shrink, shrink_thresh)
            )
        denoised = _shrink_small_values_conditional(denoised, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 8️⃣  Numerical safety – clip possible negatives due to rounding
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 9️⃣  Return a dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return denoised
