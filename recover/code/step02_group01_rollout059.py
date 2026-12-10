# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoising (PBMC benchmark)
# ----------------------------------------------------------------------
# NOTE:  All helper functions are defined at module level – no closures.

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings

# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Return the column indices of the `n_hvg` most variable genes.
    Variance is computed on the library‑size‑normalised √‑transformed matrix
    (the same space that is later used for graph construction).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised, √‑stabilised data.
    n_hvg : int or None
        Number of genes to retain.  If ``None`` or ``0`` or larger than the
        number of genes, all genes are kept.

    Returns
    -------
    hvgs : np.ndarray (dtype=int)
        Indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Fast O(n) arg‑partition on the variance vector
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
        Row‑stochastic transition matrix (the kernel of the diffusion).
    n_iter : int
        Number of diffusion steps (i.e. power of the operator).

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink only very small positive entries while leaving larger entries
    untouched.  For ``0 < x < thresh`` we apply ``x ↦ x²/(x+β)``; zeros stay
    zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative, shape (n_cells, n_genes)
    beta : float
        Shrinkage strength (larger → stronger compression of the smallest values).
    thresh : float, default = 1.0
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray, same shape as ``X``.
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


def _mix_original_and_diffused(original, diffused, mixing):
    """
    Linearly mix the original matrix with a diffused version.

    Parameters
    ----------
    original : np.ndarray
        The data before diffusion (already normalised in √‑space).
    diffused : np.ndarray
        The diffused matrix (same shape).
    mixing : float in [0, 1]
        Weight given to the diffused matrix.  ``0`` → keep original,
        ``1`` → use only diffused.

    Returns
    -------
    np.ndarray, same shape.
    """
    if mixing <= 0:
        return original
    if mixing >= 1:
        return diffused
    return (1.0 - mixing) * original + mixing * diffused


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=15,
    t=3,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=2500,
    beta_shrink=0.05,
    shrink_thresh=0.8,
    mixing=0.2,
    metric="cosine",
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion.

    The function follows the “reverse‑normalisation” pipeline that gives the
    best Poisson behaviour (denoise in √‑space, square back, then restore the
    library size).  In addition to the classic MAGIC steps it adds:

    * cosine similarity for neighbour‑graph construction,
    * averaging of two consecutive diffusion times (``t`` and ``t+1``),
    * optional linear mixing of the raw and diffused matrices,
    * a more aggressive conditional shrinkage of tiny values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, default 15
        Number of nearest neighbours for the graph.

    t : int, default 3
        Base diffusion power (the operator will be applied ``t`` and ``t+1``
        times and the results averaged).

    n_pca : int, default 50
        Dimensionality of the PCA sub‑space that `graphtools.Graph` will use.
        If the number of HVGs is smaller, ``None`` is passed automatically.

    decay : float, default 1.0
        Decay factor for the Gaussian kernel used by `graphtools`.

    knn_max : int or None, default ``knn*3``
        Upper bound on the number of neighbours examined during graph building.

    random_state : int or None, optional
        Seed for the neighbour search.

    n_jobs : int, default 2
        Number of CPU cores used by `graphtools`.

    n_hvg : int, default 2500
        Number of highly‑variable genes used to construct the neighbourhood
        graph.  Set to ``None`` or ``0`` to use all genes.

    beta_shrink : float, default 0.05
        Strength of the small‑value conditional shrinkage.  ``0`` disables the
        step completely.

    shrink_thresh : float, default 0.8
        Upper bound for values that are considered “small’’ and thus
        subject to shrinkage.

    mixing : float in [0, 1], default 0.2
        Weight of the diffused matrix in the linear combination
        ``(1‑mixing)·original + mixing·diffused``.  Small values keep more of the
        raw signal and usually improve the log‑normalised MSE.

    metric : str, default ``"cosine"``
        Distance metric used by the neighbour‑graph construction (options
        understood by :class:`graphtools.Graph`).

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
    # 1️⃣  √‑transform and per‑cell library‑size normalisation (the “reverse”
    #     normalisation” order that is known to keep the Poisson loss low)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # raw counts
    if verbose:
        print("[magic_denoise] raw matrix shape:", X_arr.shape)

    # variance‑stabilising square‑root transform (Poisson)
    X_sqrt = np.sqrt(X_arr)

    # Normalise each cell to sum = 1 (operates in the √‑space)
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    if verbose:
        print("[magic_denoise] after √ + lib‑size normalisation – "
              "mean per‑cell sum ≈", np.mean(np.sum(X_norm, axis=1)))

    # ------------------------------------------------------------------
    # 2️⃣  Highly‑variable‑gene selection (used only for graph construction)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "highly‑variable genes")

    # Sub‑matrix that defines the neighbourhood graph
    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # ``graphtools.Graph`` automatically performs PCA (if n_pca is not None)
    # and then builds an approximate nearest‑neighbour graph.
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        metric=metric,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse the *full* normalised data.
    #     We average diffusion with `t` and `t+1` steps to obtain a slightly
    #     smoother operator without the strong bias that a single large `t`
    #     can introduce.
    # ------------------------------------------------------------------
    if t <= 0:
        # No diffusion – just keep the normalised matrix
        diffused = X_norm.copy()
    else:
        diffused_t = _diffuse_data(X_norm, diff_op, t)
        diffused_tp1 = _diffuse_data(X_norm, diff_op, t + 1)
        diffused = 0.5 * (diffused_t + diffused_tp1)

    # ------------------------------------------------------------------
    # 5️⃣  Linear mixing with the original (helps to keep the log‑normalised
    #     MSE low while barely affecting the Poisson loss)
    # ------------------------------------------------------------------
    if mixing > 0:
        data = _mix_original_and_diffused(X_norm, diffused, mixing)
    else:
        data = diffused

    # ------------------------------------------------------------------
    # 6️⃣  Inverse √‑transform and restore library scaling
    # ------------------------------------------------------------------
    # (√‑space)² → count‑scale (up to a constant)
    data = np.square(data)

    # Multiply by the per‑cell √‑library size that was removed during step 1
    # (this reproduces the original “reverse” normalisation used in MAGIC)
    scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0, out=data
    )

    # ------------------------------------------------------------------
    # 7️⃣  Conditional shrinkage of very small positive values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(beta={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 8️⃣  Numerical safety – clip possible negatives caused by rounding
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 9️⃣  Return dense array with the original dimensionality
    # ------------------------------------------------------------------
    return data
