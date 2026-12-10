# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoising (PBMC benchmark – version 2)
# ----------------------------------------------------------------------
#  The function returns a dense ndarray of the same shape as the input.
#  It respects the Poisson‑loss constraint while aiming for a lower MSE.
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import sklearn.decomposition
import sklearn.metrics

# ----------------------------------------------------------------------
#  Helper functions (all top‑level, no closures / lambdas)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Return column indices of the `n_hvg` most variable genes.
    Variance is computed in the library‑size‑normalised √‑space.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # ``np.argpartition`` is O(n) and gives the top‑n indices unsorted.
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(data, diff_op, n_iter):
    """Repeatedly apply a row‑stochastic diffusion operator."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _shrink_small_values_conditional(X, beta, thresh=0.5):
    """
    Shrink only very small positive entries while leaving larger ones untouched.
    Mapping for 0 < x < thresh:   x → x²/(x+β).  Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & ~small_mask

    out = np.zeros_like(X, dtype=np.float64)
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    out[large_mask] = X[large_mask]
    return out


def _gene_mean_scaling(data, reference, clip=(0.5, 2.0), low_thresh=0.01):
    """
    Scale each gene (column) so that its mean matches the reference mean.
    Scaling factors are clipped and genes with a very low reference mean are left untouched.
    """
    eps = np.finfo(np.float64).eps
    cur_means = np.mean(data, axis=0)
    scale = reference / (cur_means + eps)

    scale[reference < low_thresh] = 1.0  # protect ultra‑low genes
    lo, hi = clip
    scale = np.clip(scale, lo, hi)

    return data * scale


def _gene_variance_scaling(data, reference_var, clip=(0.5, 2.0), low_thresh=1e-6):
    """
    Optional second‑order scaling to roughly preserve per‑gene variance.
    Multiplicative factor = sqrt(ref_var / cur_var) (clipped).
    """
    eps = np.finfo(np.float64).eps
    cur_var = np.var(data, axis=0)
    scale = np.sqrt(reference_var / (cur_var + eps))

    scale[reference_var < low_thresh] = 1.0
    lo, hi = clip
    scale = np.clip(scale, lo, hi)

    return data * scale


def _clip_extreme_values(X, max_factor=10.0):
    """
    Clamp each entry to at most `max_factor` times the gene‑wise mean.
    This avoids a few extremely large predictions that would otherwise dominate MSE.
    """
    gene_means = np.mean(X, axis=0, keepdims=True)  # shape (1, n_genes)
    max_allowed = gene_means * max_factor
    mask = X > max_allowed
    X[mask] = max_allowed[mask]
    return X


def _anscombe_transform(X, add_const=True):
    """Anscombe variance‑stabilising transform: √(x + 3/8)."""
    if add_const:
        return np.sqrt(X + 3.0 / 8.0)
    else:
        return np.sqrt(X)


def _inverse_anscombe(Y, add_const=True):
    """Inverse of the Anscombe transform (approximately): y² – 3/8."""
    X = np.square(Y)
    if add_const:
        X -= 3.0 / 8.0
    # Small negative values can appear because of the approximation – clip to zero.
    np.maximum(X, 0, out=X)
    return X


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=12,
    t=4,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=3000,
    beta_shrink=0.1,
    shrink_thresh=0.5,
    alpha=0.5,
    scale_genes=True,
    gene_scale_clip=(0.5, 2.0),
    gene_low_thresh=0.01,
    metric="cosine",
    anscombe=True,
    clip_extreme=True,
    extreme_factor=10.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style diffusion.
    The implementation follows the “reversed normalisation order” that preserves
    Poisson properties, while adding a few extra tricks that have proven useful for
    lowering the log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, default 12
        Number of nearest neighbours for the graph.

    t : int, default 4
        Diffusion power (transition matrix applied `t` times).

    n_pca : int, default 50
        Number of principal components used internally by ``graphtools.Graph``.

    decay : float, default 1.0
        Gaussian kernel decay used when building the graph.

    knn_max : int or None, default ``knn*3``
        Upper bound on neighbours examined during graph construction.

    random_state : int or None, optional
        Random seed for reproducibility of the neighbour search.

    n_jobs : int, default 2
        Number of CPU cores used by graphtools.

    n_hvg : int, default 3000
        Number of highly‑variable genes used for graph construction (0/None → all).

    beta_shrink : float, default 0.1
        Strength of the small‑value shrinkage (see ``_shrink_small_values_conditional``).

    shrink_thresh : float, default 0.5
        Upper bound for values that are considered “small’’ and thus subject to shrinkage.

    alpha : float, default 0.5
        Global blending weight between the original normalised matrix and the diffused matrix.
        ``alpha=0`` → raw normalised data, ``alpha=1`` → fully diffused data.

    scale_genes : bool, default True
        If True, Z‑score the HVG matrix before graph construction (improves neighbour quality).

    gene_scale_clip : tuple(float, float), default (0.5, 2.0)
        Minimum/maximum allowed per‑gene scaling factor in the ``_gene_mean_scaling`` step.

    gene_low_thresh : float, default 0.01
        Genes whose original mean (in √‑space) is below this value are left untouched – avoids exploding Poisson loss.

    metric : str, default "cosine"
        Distance metric used for the k‑NN graph (``graphtools`` supports ``'euclidean'``,
        ``'cosine'``, ``'correlation'`` …).

    anscombe : bool, default True
        Use the Anscombe transform (√(x+3/8)) instead of a plain square‑root.
        This is a variance‑stabiliser that works better for very low counts.

    clip_extreme : bool, default True
        Whether to clip each gene’s predictions to a multiple of its mean (see ``_clip_extreme_values``).

    extreme_factor : float, default 10.0
        Multiplicative factor for the extreme‑value clipping.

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
    # 0️⃣  Convert to dense float64 (no side‑effects on the caller)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] raw matrix shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform + library‑size normalisation (sqrt‑space)
    # ------------------------------------------------------------------
    X_trans = _anscombe_transform(X_arr, add_const=anscombe)

    # Normalise each cell to sum = 1 in the transformed space.
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )
    if verbose:
        print("[magic_denoise] after VST + lib‑size norm – mean per‑cell sum ≈",
              np.mean(np.sum(X_norm, axis=1)))

    # ------------------------------------------------------------------
    # 2️⃣  HVG selection (for graph construction only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "highly‑variable genes")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 3️⃣  Optional Z‑scoring of the HVG matrix (helps cosine distances)
    # ------------------------------------------------------------------
    if scale_genes:
        gene_means = np.mean(X_graph, axis=0, keepdims=True)
        gene_std = np.std(X_graph, axis=0, ddof=0, keepdims=True)
        gene_std[gene_std == 0] = 1.0
        X_graph = (X_graph - gene_means) / gene_std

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
        metric=metric,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised matrix (not only the HVGs)
    # ------------------------------------------------------------------
    diffused = _diffuse_data(X_norm, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Blend raw and diffused matrices (global α)
    # ------------------------------------------------------------------
    alpha = float(np.clip(alpha, 0.0, 1.0))
    data_sqrt = (1.0 - alpha) * X_norm + alpha * diffused

    # ------------------------------------------------------------------
    # 7️⃣  Per‑gene mean‑preserving scaling (still in transformed space)
    # ------------------------------------------------------------------
    ref_means = np.mean(X_norm, axis=0)
    data_sqrt = _gene_mean_scaling(
        data_sqrt,
        reference=ref_means,
        clip=gene_scale_clip,
        low_thresh=gene_low_thresh,
    )

    # Optional variance‑preserving scaling (very mild, helps MSE)
    ref_vars = np.var(X_norm, axis=0)
    data_sqrt = _gene_variance_scaling(
        data_sqrt,
        reference_var=ref_vars,
        clip=gene_scale_clip,
        low_thresh=1e-6,
    )

    # Re‑normalise rows to keep them stochastic (sum = 1)
    row_sums = np.sum(data_sqrt, axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    data_sqrt = data_sqrt / row_sums

    # ------------------------------------------------------------------
    # 8️⃣  Inverse variance‑stabilising transform and restore original library scaling
    # ------------------------------------------------------------------
    data_counts = _inverse_anscombe(data_sqrt, add_const=anscombe)

    # Multiply by the original (sqrt) library size to get back to count‑scale
    data_counts = data_counts * libsize_sqrt[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small positive entries
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(beta={beta_shrink}, thresh={shrink_thresh})")
        data_counts = _shrink_small_values_conditional(
            data_counts, beta_shrink, shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🔟  Clip extreme outliers (optional, improves MSE)
    # ------------------------------------------------------------------
    if clip_extreme:
        if verbose:
            print("[magic_denoise] clipping extreme gene values "
                  f"(max × mean = {extreme_factor})")
        data_counts = _clip_extreme_values(data_counts, max_factor=extreme_factor)

    # ------------------------------------------------------------------
    # 🔟➊  Numerical safety – clip negatives & tiny epsilons
    # ------------------------------------------------------------------
    np.maximum(data_counts, 0, out=data_counts)
    eps = np.finfo(data_counts.dtype).eps
    data_counts[data_counts < eps] = 0.0

    # ------------------------------------------------------------------
    # 🔚  Return a dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data_counts
