# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoising for the PBMC benchmark
# ----------------------------------------------------------------------
#   – multi‑scale diffusion (average of t steps)
#   – larger knn and stronger blending (α=0.8)
#   – tighter per‑gene mean scaling
#   – more aggressive conditional shrinkage of tiny values
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import graphtools


# ----------------------------------------------------------------------
#  Helper functions (all top‑level)
# ----------------------------------------------------------------------
def _select_hvg(X_norm, n_hvg):
    """
    Return column indices of the most variable genes (based on variance
    in the library‑size‑normalised √‑space).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑transformed data.
    n_hvg : int or None
        Number of HVGs to select.

    Returns
    -------
    np.ndarray of dtype int
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])
    variances = np.var(X_norm, axis=0)
    # argpartition is O(n) and returns unsorted top‑n indices
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average(data, diff_op, n_iter):
    """
    Compute the average of the first `n_iter` diffusions:
        (P·X + P²·X + … + Pⁿ·X) / n_iter
    where `P` is the row‑stochastic diffusion operator.

    Parameters
    ----------
    data : np.ndarray (n_cells, n_features), row‑stochastic
    diff_op : scipy.sparse.spmatrix (n_cells, n_cells), row‑stochastic
    n_iter : int, number of diffusion steps to average

    Returns
    -------
    np.ndarray, same shape as ``data``
    """
    # accumulator for the sum of diffusions
    acc = np.zeros_like(data, dtype=np.float64)
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)          # Pⁱ·X
        acc += cur
    return acc / float(n_iter)


def _shrink_small_values_conditional(X, beta, thresh=0.5):
    """
    Shrink only very small positive entries (x < thresh) using
        f(x) = x² / (x + beta)
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray (non‑negative)
    beta : float > 0
    thresh : float, cutoff for “small”

    Returns
    -------
    np.ndarray, same shape as ``X``
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X)
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & ~small_mask

    # shrink small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    # keep larger values unchanged
    out[large_mask] = X[large_mask]
    return out


def _gene_mean_scaling(data_sqrt, reference_means,
                       clip=(0.8, 1.2), low_thresh=0.005):
    """
    Rescale each gene (column) of a √‑normalised matrix so that its column‑wise
    mean matches the reference mean. Scaling factors are clipped to a safe
    interval and are not applied to genes with a very low reference mean.

    Parameters
    ----------
    data_sqrt : np.ndarray, shape (n_cells, n_genes)
        √‑normalised matrix that will be rescaled.
    reference_means : np.ndarray, shape (n_genes,)
        Target column‑wise means (e.g. the original X_norm means).
    clip : tuple(float, float)
        Minimum and maximum allowed scaling factor.
    low_thresh : float
        Genes with a reference mean below this are left untouched.

    Returns
    -------
    np.ndarray, same shape as ``data_sqrt``
    """
    eps = np.finfo(np.float64).eps
    cur_means = np.mean(data_sqrt, axis=0)
    scale = reference_means / (cur_means + eps)

    # Do not touch genes that are essentially absent in the original data
    scale[reference_means < low_thresh] = 1.0

    lo, hi = clip
    scale = np.clip(scale, lo, hi)

    # Column‑wise scaling
    data_sqrt = data_sqrt * scale
    return data_sqrt


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn=20,
    t=4,
    n_pca=30,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=3000,
    beta_shrink=0.1,
    shrink_thresh=0.5,
    alpha=0.8,
    scale_genes=True,
    gene_scale_clip=(0.8, 1.2),
    gene_low_thresh=0.005,
    multi_scale=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC‑style
    diffusion.  The procedure follows the “reversed normalisation order” that
    preserves Poisson properties and adds a few tweaks (multi‑scale diffusion,
    tighter gene‑wise scaling and more aggressive small‑value shrinkage) to
    lower the log‑normalised MSE while keeping the Poisson loss well below the
    acceptance threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs : int / float
        Graph‑construction parameters passed to :class:`graphtools.Graph`.

    n_hvg : int or None
        Number of highly‑variable genes used only for graph construction.
        ``None``/``0`` → use all genes.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of tiny positive entries.
        Set ``beta_shrink=0`` to disable this step.

    alpha : float in [0, 1]
        Weight of the diffused matrix when blended with the original
        row‑stochastic normalised data.

    scale_genes : bool
        If True, Z‑score the HVG matrix before graph construction.

    gene_scale_clip : tuple(float, float)
        Min / max per‑gene scaling factor in the mean‑preserving scaling step.

    gene_low_thresh : float
        Genes whose original √‑space mean is below this are left untouched.

    multi_scale : bool
        Use the average of the first ``t`` diffusion steps (recommended).
        If False, the classic ``t``‑step power is used.

    verbose : bool
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Raw → √‑transform → library‑size normalisation (√‑space)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense float
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # Square‑root variance‑stabilising transform (Poisson)
    X_sqrt = np.sqrt(X_arr)

    # Normalise each cell to sum = 1 **in the √‑space**
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    if verbose:
        print("[magic_denoise] sqrt‑norm – mean row sum ≈",
              np.mean(np.sum(X_norm, axis=1)))

    # ------------------------------------------------------------------
    # 2️⃣  HVG selection (variance based) – for graph construction only
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 3️⃣  Optional Z‑scoring of the HVG matrix
    # ------------------------------------------------------------------
    if scale_genes:
        gene_means = np.mean(X_graph, axis=0)
        gene_std = np.std(X_graph, axis=0)
        gene_std[gene_std == 0] = 1.0
        X_graph = (X_graph - gene_means) / gene_std

    # ------------------------------------------------------------------
    # 4️⃣  Build the k‑NN graph (Nystrom approximation is default in graphtools)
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
    diff_op = graph.diff_op          # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data
    # ------------------------------------------------------------------
    if multi_scale:
        diffused = _diffuse_average(X_norm, diff_op, t)
    else:
        # classic power‑law diffusion
        diffused = X_norm.copy()
        for _ in range(t):
            diffused = diff_op.dot(diffused)

    # ------------------------------------------------------------------
    # 6️⃣  Blend original and diffused matrices (global α)
    # ------------------------------------------------------------------
    alpha = float(np.clip(alpha, 0.0, 1.0))
    data_sqrt = (1.0 - alpha) * X_norm + alpha * diffused

    # ------------------------------------------------------------------
    # 7️⃣  Per‑gene mean‑preserving scaling (still in √‑space)
    # ------------------------------------------------------------------
    ref_means = np.mean(X_norm, axis=0)          # original row‑stochastic means
    data_sqrt = _gene_mean_scaling(
        data_sqrt,
        reference_means=ref_means,
        clip=gene_scale_clip,
        low_thresh=gene_low_thresh,
    )

    # Re‑normalise rows to keep them stochastic (sum = 1)
    row_sums = np.sum(data_sqrt, axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0          # safety guard
    data_sqrt = data_sqrt / row_sums

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    # Square to go back from √‑space → count‑like space
    data_counts = np.square(data_sqrt)
    # Multiply by the original per‑cell library size (from the √‑space)
    data_counts = data_counts * libsize_sqrt[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small positive entries
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Conditional shrinkage – β =", beta_shrink,
                  "thresh =", shrink_thresh)
        data_counts = _shrink_small_values_conditional(
            data_counts, beta_shrink, shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🔟  Numerical safety – clip negatives & tiny epsilons
    # ------------------------------------------------------------------
    np.maximum(data_counts, 0.0, out=data_counts)
    eps = np.finfo(data_counts.dtype).eps
    data_counts[data_counts < eps] = 0.0

    # ------------------------------------------------------------------
    # 🔚  Return dense array (same shape as input)
    # ------------------------------------------------------------------
    return data_counts


# ----------------------------------------------------------------------
#  End of file
# ----------------------------------------------------------------------
