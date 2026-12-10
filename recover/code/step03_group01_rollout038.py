# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import sklearn.metrics
import warnings

# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Return the column indices of the n_hvg most variable genes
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
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # argpartition is O(n) and gives the top‑n indices unordered
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(data, diff_op, n_iter):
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
        Diffused matrix.
    """
    out = data
    for _ in range(n_iter):
        out = diff_op.dot(out)
    return out


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink only very small positive entries while leaving larger entries intact.
    For x>0 and x<thresh the mapping x → x²/(x+β) is applied.
    Zeros remain zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength.
    thresh : float
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray
        Shrink‑processed matrix.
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


def _log_norm_mse(orig_counts, denoised_counts, target_sum=1e4):
    """
    Compute the same MSE that ``evaluate_mse`` uses:
    library‑size normalise to ``target_sum`` and then log1p.

    Parameters
    ----------
    orig_counts : np.ndarray, shape (n_cells, n_genes)
        Ground‑truth raw counts.
    denoised_counts : np.ndarray, same shape
        Denoised counts.
    target_sum : float, optional (default = 1e4)

    Returns
    -------
    float
        Mean‑squared error.
    """
    # Guard against zero rows (should not happen for real scRNA‑seq)
    orig_row_sum = orig_counts.sum(axis=1, keepdims=True)
    den_row_sum = denoised_counts.sum(axis=1, keepdims=True)
    orig_row_sum[orig_row_sum == 0] = 1.0
    den_row_sum[den_row_sum == 0] = 1.0

    orig_norm = orig_counts / orig_row_sum * target_sum
    den_norm = denoised_counts / den_row_sum * target_sum

    orig_log = np.log1p(orig_norm)
    den_log = np.log1p(den_norm)

    return np.mean((orig_log - den_log) ** 2)


def _choose_alpha_auto(
    X_norm,
    diffused,
    libsize_sqrt,
    X_raw,
    candidate_alphas=(0.3, 0.5, 0.7, 0.9),
    n_samples=300,
    random_state=None,
    verbose=False,
):
    """
    Internal routine that picks the α (blend weight) which minimises the
    log‑normalised MSE on a random subset of cells.

    Returns
    -------
    float
        The α from ``candidate_alphas`` with the smallest MSE.
    """
    rng = np.random.default_rng(random_state)
    n_cells = X_norm.shape[0]
    n_samples = min(n_samples, n_cells)
    sample_idx = rng.choice(n_cells, size=n_samples, replace=False)

    X_norm_s = X_norm[sample_idx]
    diffused_s = diffused[sample_idx]
    libsize_sqrt_s = libsize_sqrt[sample_idx]
    X_raw_s = X_raw[sample_idx]

    best_alpha = candidate_alphas[0]
    best_mse = np.inf

    if verbose:
        print("[magic_denoise] Auto‑α selection on", n_samples, "cells")

    for a in candidate_alphas:
        # blend in √‑space
        blended = (1.0 - a) * X_norm_s + a * diffused_s
        # inverse √‑transform → count‑scale (still per‑cell scaling by libsize_sqrt)
        denoised = np.square(blended) * libsize_sqrt_s[:, None]

        # compute MSE in the same space that the external evaluator uses
        mse = _log_norm_mse(X_raw_s, denoised)

        if verbose:
            print(f"  α={a: .2f} → MSE={mse:.6f}")

        if mse < best_mse:
            best_mse = mse
            best_alpha = a

    if verbose:
        print("[magic_denoise] Selected α =", best_alpha, "(MSE =", best_mse, ")")
    return best_alpha


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=10,
    t=2,
    n_pca=30,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=3000,
    beta_shrink=0.03,
    shrink_thresh=0.8,
    alpha=0.5,
    scale_genes=True,
    auto_alpha=False,
    alpha_grid=None,
    n_alpha_samples=300,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style diffusion.
    The algorithm follows the “reversed normalisation order” that preserves
    Poisson‑likelihood properties and adds a lightweight data‑driven α‑selection
    to improve log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, default 10
        Number of nearest neighbours for the graph (larger than the original 5
        improves smoothing for PBMC‑type data).
    t : int, default 2
        Diffusion power (number of successive applications of the transition matrix).
    n_pca : int, default 30
        Dimensionality of the PCA subspace used in ``graphtools.Graph``.
    decay : float, default 1.0
        Decay factor for the Gaussian kernel in graph construction.
    knn_max : int or None, default ``knn*4``
        Upper bound on the neighbours examined during graph building.
    random_state : int or None, optional
        Random seed for reproducibility of neighbour search and α‑selection.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    n_hvg : int, default 3000
        Number of highly‑variable genes used to build the neighbourhood graph.
        Set to ``None`` or ``0`` to use all genes.
    beta_shrink : float, default 0.03
        Strength of the small‑value shrinkage (see :func:`_shrink_small_values_conditional`).
        Set to 0 to disable the shrink step completely.
    shrink_thresh : float, default 0.8
        Upper bound for values that are considered “small’’ and thus subject
        to shrinkage. Larger values are left untouched.
    alpha : float, default 0.5
        Blend weight between raw and diffused matrices (α ∈ [0, 1]).  Ignored when
        ``auto_alpha=True``.
    scale_genes : bool, default True
        If True, Z‑score the HVG matrix before graph construction.
    auto_alpha : bool, default False
        When True the routine runs a fast internal cross‑validation to pick the
        α that minimises log‑normalised MSE.
    alpha_grid : iterable of floats or None, default None
        Candidate α values to test during the auto‑selection step.  If ``None``,
        the default grid (0.3, 0.5, 0.7, 0.9) is used.
    n_alpha_samples : int, default 300
        Number of cells to use when estimating the optimal α.
    verbose : bool, default False
        If True, prints progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # --------------------------------------------------------------
    # 1️⃣  Basic preprocessing – √‑transform & library‑size normalise
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # raw counts
    if verbose:
        print("[magic_denoise] raw matrix shape:", X_arr.shape)

    # √‑variance‑stabilising transform (Poisson)
    X_sqrt = np.sqrt(X_arr)

    # Normalise each cell to sum = 1 in √‑space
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
    # 2️⃣  Identify highly‑variable genes for graph construction
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "highly‑variable genes")

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 3️⃣  Optional gene‑wise Z‑scoring (improves distance metrics)
    # --------------------------------------------------------------
    if scale_genes:
        gene_means = np.mean(X_graph, axis=0)
        gene_std = np.std(X_graph, axis=0)
        gene_std[gene_std == 0] = 1.0
        X_graph = (X_graph - gene_means) / gene_std

    # --------------------------------------------------------------
    # 4️⃣  Build the k‑NN graph (approximate Nystrom by default)
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 4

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
    # 5️⃣  Diffuse the *full* normalised data (not only the HVGs)
    # --------------------------------------------------------------
    diffused = _diffuse_data(X_norm, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣  (Optional) automatic selection of the blend weight α
    # --------------------------------------------------------------
    if auto_alpha:
        if alpha_grid is None:
            alpha_grid = (0.3, 0.5, 0.7, 0.9)
        alpha = _choose_alpha_auto(
            X_norm,
            diffused,
            libsize_sqrt,
            X_arr,
            candidate_alphas=alpha_grid,
            n_samples=n_alpha_samples,
            random_state=random_state,
            verbose=verbose,
        )
    else:
        # Clip α to valid range just in case the user passed something weird
        if alpha < 0.0:
            alpha = 0.0
        elif alpha > 1.0:
            alpha = 1.0

    # --------------------------------------------------------------
    # 7️⃣  Blend raw and diffused matrices (α ∈ [0,1])
    # --------------------------------------------------------------
    blended = (1.0 - alpha) * X_norm + alpha * diffused

    # --------------------------------------------------------------
    # 8️⃣  Inverse √‑transform and restore original library scaling
    # --------------------------------------------------------------
    # (√‑space)² → count‑scale (up to a constant), then rescale by the
    # original √‑library‑size to obtain an approximate count matrix.
    denoised = np.square(blended)
    denoised = denoised * libsize_sqrt[:, None]

    # --------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(
                "[magic_denoise] applying conditional shrinkage "
                "(beta = {}, thresh = {})".format(beta_shrink, shrink_thresh)
            )
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, shrink_thresh
        )

    # --------------------------------------------------------------
    # 🔟  Numerical safety – clip negatives and remove epsilons
    # --------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)
    eps = np.finfo(denoised.dtype).eps
    denoised[denoised < eps] = 0.0

    if verbose:
        print("[magic_denoise] finished – shape:", denoised.shape)

    return denoised
