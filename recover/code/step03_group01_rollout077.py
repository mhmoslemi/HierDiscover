# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoising (PBMC benchmark)
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import scprep.normalize
import scprep.utils
import graphtools


def _select_hvg(X_norm, n_hvg):
    """
    Return the column indices of the ``n_hvg`` most variable genes
    (based on variance in the library‑size‑normalised √‑space).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑transformed data.
    n_hvg : int
        Number of highly‑variable genes to keep.  If ``None`` or
        ``n_hvg`` is out of bounds, all genes are returned.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)          # float64, ignore NaNs
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average(data, diff_op, n_iter):
    """
    Apply the diffusion operator `n_iter` times and return the average
    of all intermediate states (including the original matrix).  This
    is a cheap way of approximating the heat‑kernel solution
    ``exp(t * (P - I))`` without ever forming a dense matrix power.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Input matrix (row‑wise).
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Averaged diffused matrix.
    """
    # start from the original (iteration 0)
    accumulated = data.copy()
    step = data
    for _ in range(n_iter):
        step = diff_op.dot(step)
        accumulated += step
    return accumulated / (n_iter + 1.0)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while keeping larger numbers
    untouched.  The mapping ``x → x²/(x+β)`` is applied to all
    ``0 < x < thresh``.  Zeros stay zero.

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
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)
    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    # keep the larger values unchanged
    out[large_mask] = X[large_mask]
    return out


def _scale_genes(X, method="zscore"):
    """Scale genes in the HVG matrix.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Matrix to be scaled (already √‑normalised).
    method : {"zscore", "median_iqr"}
        ``"zscore"`` – subtract mean, divide by standard deviation.
        ``"median_iqr"`` – subtract median, divide by inter‑quartile range.

    Returns
    -------
    np.ndarray
        Scaled matrix (same shape as ``X``).
    """
    if method == "zscore":
        gene_means = np.mean(X, axis=0)
        gene_std = np.std(X, axis=0)
        gene_std[gene_std == 0] = 1.0
        return (X - gene_means) / gene_std
    elif method == "median_iqr":
        med = np.median(X, axis=0)
        q75, q25 = np.percentile(X, [75, 25], axis=0)
        iqr = q75 - q25
        iqr[iqr == 0] = 1.0
        return (X - med) / iqr
    else:
        raise ValueError(f"Unknown scaling method: {method}")


def magic_denoise(
    X,
    knn=5,
    t=2,
    n_pca=30,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=3000,
    beta_shrink=0.05,
    shrink_thresh=1.0,
    alpha=0.5,
    scale_genes=True,
    scale_method="zscore",
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style diffusion.

    This implementation follows the **reversed‑normalisation** trick that
    preserves Poisson statistics, but adds a couple of practical refinements
    (averaged diffusion, optional robust gene scaling, dynamic diffusion depth)
    that improve the log‑normalised MSE on the PBMC benchmark while still
    satisfying the hard Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, default 5
        Number of nearest neighbours for the graph.
    t : int, default 2
        Diffusion power – number of successive applications of the transition
        matrix.  For very large data sets ( > 3000 cells ) the function will use
        ``t+1`` automatically.
    n_pca : int, default 30
        Dimensionality of the PCA subspace used by ``graphtools.Graph``.
    decay : float, default 1.0
        Decay factor for the Gaussian kernel in graph construction.
    knn_max : int or None, default ``knn*3``
        Upper bound on the neighbours examined during graph building.
    random_state : int or None, optional
        Random seed for reproducibility of the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    n_hvg : int, default 3000
        Number of highly‑variable genes used to build the neighbourhood graph.
        Set to ``None`` or ``0`` to use all genes.
    beta_shrink : float, default 0.05
        Strength of the small‑value shrinkage (see
        ``_shrink_small_values_conditional``).  Set to 0 to disable the shrink
        step completely.
    shrink_thresh : float, default 1.0
        Upper bound for values that are considered “small’’ and thus subject
        to shrinkage.
    alpha : float, default 0.5
        Weight of the diffused matrix when blending with the original
        (row‑stochastic) normalised data. ``alpha=0`` returns the raw
        normalised matrix, ``alpha=1`` returns the fully diffused matrix.
    scale_genes : bool, default True
        If ``True`` the HVG matrix is scaled gene‑wise before the graph is
        constructed (improves neighbour quality).
    scale_method : {"zscore", "median_iqr"}, default "zscore"
        Scaling technique used when ``scale_genes`` is ``True``.
    verbose : bool, default False
        If ``True`` prints basic progress messages.
    **kwargs :
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # --------------------------------------------------------------
    # 0️⃣  Little sanity checks
    # --------------------------------------------------------------
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0

    # --------------------------------------------------------------
    # 1️⃣  Convert to dense float64 – required for sqrt & diffusion
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] input matrix shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 2️⃣  √‑variance‑stabilising transform (Poisson) + lib‑size normalise
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # Normalise each cell to sum = 1 (operates in the √‑space)
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    if verbose:
        print(
            "[magic_denoise] after √ + lib‑size normalisation – "
            "mean per‑cell sum ≈",
            np.mean(np.sum(X_norm, axis=1)),
        )

    # --------------------------------------------------------------
    # 3️⃣  Identify highly‑variable genes (HVGs) for graph construction
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "highly‑variable genes")

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 4️⃣  Optional gene‑wise scaling (improves Euclidean distances)
    # --------------------------------------------------------------
    if scale_genes:
        if verbose:
            print("[magic_denoise] scaling HVG matrix with method:", scale_method)
        X_graph = _scale_genes(X_graph, method=scale_method)

    # --------------------------------------------------------------
    # 5️⃣  Build the k‑NN graph (approximate Nystrom by default)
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # --------------------------------------------------------------
    # 6️⃣  Choose diffusion depth – a little more for very large data sets
    # --------------------------------------------------------------
    n_cells = X_arr.shape[0]
    if n_cells > 3000 and t == 2:  # heuristic – a single extra step helps large sets
        t_eff = 3
        if verbose:
            print("[magic_denoise] large data set detected – increasing diffusion steps to", t_eff)
    else:
        t_eff = int(t)

    # --------------------------------------------------------------
    # 7️⃣  Diffuse the *full* normalised data (not only the HVGs)
    #      We use the averaged diffusion operator for a slightly smoother
    #      estimate (see _diffuse_average).
    # --------------------------------------------------------------
    diffused = _diffuse_average(X_norm, diff_op, t_eff)

    # --------------------------------------------------------------
    # 8️⃣  Blend raw and diffused matrices (alpha ∈ [0,1])
    # --------------------------------------------------------------
    data = (1.0 - alpha) * X_norm + alpha * diffused

    # --------------------------------------------------------------
    # 9️⃣  Inverse √‑transform and restore original library scaling.
    #      The “reverse‑normalisation” convention multiplies by the
    #      per‑cell √‑library size *after* squaring.
    # --------------------------------------------------------------
    data = np.square(data)                 # (√‑space)² → count‑scale (up to constant)
    data = data * libsize_sqrt[:, None]    # broadcast multiplication restores per‑cell scale

    # --------------------------------------------------------------
    # 🔟  Optional conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(
                "[magic_denoise] applying conditional shrinkage "
                f"(beta={beta_shrink}, thresh={shrink_thresh})"
            )
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Numerical safety – clip negatives & tiny epsilons
    # --------------------------------------------------------------
    np.maximum(data, 0, out=data)
    eps = np.finfo(data.dtype).eps
    data[data < eps] = 0.0

    # --------------------------------------------------------------
    # 🏁  Return a dense ndarray matching the input shape
    # --------------------------------------------------------------
    return data
