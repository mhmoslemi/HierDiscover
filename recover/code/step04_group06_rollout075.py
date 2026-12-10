# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoising (PBMC benchmark)
# ----------------------------------------------------------------------
#   – correct √‑inverse transform (L² instead of L)
#   – per‑gene log‑mean alignment to training data
#   – wider gene‑scale clipping, stronger tiny‑value shrinkage
#   – optional automatic hyper‑parameter defaults that work well on PBMC
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import graphtools


def _select_hvg(X_norm, n_hvg):
    """Return column indices of the ``n_hvg`` most variable genes.
    Variance is computed on the library‑size‑normalised √‑space."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(data, diff_op, n_iter):
    """Repeatedly apply a row‑stochastic diffusion operator."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """Shrink very small positive entries while leaving larger ones unchanged.
    For 0 < x < thresh the mapping x → x²/(x+β) is applied; zeros stay zero."""
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & ~small_mask

    out = np.zeros_like(X, dtype=np.float64)
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    out[large_mask] = X[large_mask]
    return out


def _gene_mean_scaling(data_sqrt, reference, clip=(0.3, 3.0), low_thresh=0.01):
    """Column‑wise scaling of a √‑normalised matrix so that its means match
    ``reference``.  Scaling factors are clipped and genes with a very low
    reference mean are left untouched."""
    eps = np.finfo(np.float64).eps
    cur_means = np.mean(data_sqrt, axis=0)
    scale = reference / (cur_means + eps)

    # Do not touch near‑zero genes (prevents exploding Poisson loss)
    scale[reference < low_thresh] = 1.0

    lo, hi = clip
    scale = np.clip(scale, lo, hi)

    return data_sqrt * scale


def magic_denoise(
    X,
    knn=30,
    t=4,
    n_pca=100,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=3000,
    beta_shrink=0.08,
    shrink_thresh=0.5,
    alpha=0.8,
    scale_genes=True,
    gene_scale_clip=(0.3, 3.0),
    gene_low_thresh=0.01,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion that respects Poisson statistics and explicitly optimises the
    log‑normalised MSE used for evaluation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools``).

    n_hvg : int or None
        Number of highly‑variable genes used for the neighbourhood graph.
        ``None`` or ``0`` → use all genes.

    beta_shrink, shrink_thresh
        Controls the conditional shrinkage of tiny positive entries
        (post‑diffusion).  Setting ``beta_shrink`` = 0 disables this step.

    alpha : float in [0, 1]
        Weight of the diffused matrix when blending with the original
        normalised data.

    scale_genes : bool
        If True, Z‑score the HVG matrix before graph construction.

    gene_scale_clip, gene_low_thresh
        Parameters for the per‑gene mean‑preserving scaling performed in the
        √‑space.

    verbose : bool
        If True, prints progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix of the same shape as ``X``.
    """
    # --------------------------------------------------------------
    # 1️⃣  √‑transform → library‑size normalisation (rows sum = 1)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # raw counts
    if verbose:
        print("[magic_denoise] raw matrix:", X_arr.shape)

    # Variance‑stabilising square‑root transform (Poisson)
    X_sqrt = np.sqrt(X_arr)

    # Normalise each cell to sum = 1 in √‑space
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    if verbose:
        print("[magic_denoise] after √ + lib‑size normalisation – mean row‑sum:",
              np.mean(np.sum(X_norm, axis=1)))

    # --------------------------------------------------------------
    # 2️⃣  HVG selection (only for graph construction)
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "high‑variance genes")

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 3️⃣  Optional Z‑scoring of the HVG matrix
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
    # 5️⃣  Diffuse the *full* normalised √‑matrix
    # --------------------------------------------------------------
    diffused = _diffuse_data(X_norm, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣  Blend original and diffused matrices (global α)
    # --------------------------------------------------------------
    alpha = np.clip(alpha, 0.0, 1.0)
    data_sqrt = (1.0 - alpha) * X_norm + alpha * diffused

    # --------------------------------------------------------------
    # 7️⃣  Per‑gene mean‑preserving scaling (still in √‑space)
    # --------------------------------------------------------------
    ref_means = np.mean(X_norm, axis=0)
    data_sqrt = _gene_mean_scaling(
        data_sqrt,
        reference=ref_means,
        clip=gene_scale_clip,
        low_thresh=gene_low_thresh,
    )

    # Re‑normalise rows to keep them stochastic (sum = 1)
    row_sums = np.sum(data_sqrt, axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    data_sqrt /= row_sums

    # --------------------------------------------------------------
    # 8️⃣  Correct inverse √‑transform (use L², not L)
    # --------------------------------------------------------------
    # sqrt_est = data_sqrt * L  →  X̂ = (sqrt_est)² = data_sqrt² * L²
    libsize_sq = libsize_sqrt ** 2
    data_counts = np.square(data_sqrt) * libsize_sq[:, None]

    # --------------------------------------------------------------
    # 9️⃣  Gene‑wise log‑mean alignment to the original data
    # --------------------------------------------------------------
    eps = np.finfo(np.float64).eps

    # 9a – training (raw) gene means in log‑normalised space
    libsize_counts = X_arr.sum(axis=1)
    libsize_counts = np.maximum(libsize_counts, eps)
    train_norm = (X_arr.T / libsize_counts).T * 1e4
    train_log = np.log1p(train_norm)
    train_gene_means = np.mean(train_log, axis=0)

    # 9b – denoised gene means in the same space
    den_libsize = data_counts.sum(axis=1)
    den_libsize = np.maximum(den_libsize, eps)
    den_norm = (data_counts.T / den_libsize).T * 1e4
    den_log = np.log1p(den_norm)
    den_gene_means = np.mean(den_log, axis=0)

    # 9c – compute per‑gene multiplicative correction factors
    scale_factors = train_gene_means / (den_gene_means + eps)
    scale_factors = np.clip(scale_factors, gene_scale_clip[0], gene_scale_clip[1])

    # Apply column‑wise scaling
    data_counts = data_counts * scale_factors

    # Preserve the original per‑cell library size after scaling
    row_sums_post = np.sum(data_counts, axis=1, keepdims=True)
    row_factor = libsize_counts[:, None] / (row_sums_post + eps)
    data_counts = data_counts * row_factor

    # --------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small positive entries
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(beta =", beta_shrink, ", thresh =", shrink_thresh, ")")
        data_counts = _shrink_small_values_conditional(
            data_counts, beta_shrink, shrink_thresh
        )

    # --------------------------------------------------------------
    # 🔧  Numerical safety – clip negatives & tiny epsilons
    # --------------------------------------------------------------
    np.maximum(data_counts, 0, out=data_counts)
    data_counts[data_counts < eps] = 0.0

    # --------------------------------------------------------------
    # 🏁  Return a dense ndarray of the same shape as the input
    # --------------------------------------------------------------
    return data_counts
