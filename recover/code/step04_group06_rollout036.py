# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoising (PBMC benchmark) – improved version
# ----------------------------------------------------------------------
#   • dispersion‑based HVG selection
#   • adaptive per‑gene blending of raw & diffused signals
#   • adaptive knn based on dataset size
#   • larger default PCA dimensionality
#   • more conservative shrinkage
#   • all helper functions defined at top level (no closures / lambdas)
# ----------------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools

# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg):
    """
    Select highly‑variable genes using a simple dispersion metric
    (variance / mean).  Returns column indices of the top `n_hvg` genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑transformed data (non‑negative).
    n_hvg : int
        Number of genes to keep; if ``None`` or ``<=0`` all genes are kept.

    Returns
    -------
    np.ndarray
        Indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Compute gene‑wise mean and variance (both in √‑space)
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    eps = np.finfo(np.float64).eps
    dispersion = gene_vars / (gene_means + eps)

    # Select top‑dispersion genes
    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(data, diff_op, n_iter):
    """
    Apply the row‑stochastic diffusion operator `diff_op` repeatedly.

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
        Diffused matrix (same shape as ``data``).
    """
    out = data
    for _ in range(n_iter):
        out = diff_op.dot(out)
    return out


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink only very small positive entries while leaving larger entries
    intact (the mapping x → x²/(x+β) for 0 < x < thresh).

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength (positive).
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
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    out[large_mask] = X[large_mask]
    return out


def _gene_mean_scaling(data_sqrt, reference, clip=(0.5, 2.0), low_thresh=0.01):
    """
    Rescale each gene (column) of a √‑normalised matrix so that its
    column‑wise mean matches the reference mean (the original
    √‑normalised means).  Scaling factors are clipped and genes with very
    low reference means are left untouched.

    Parameters
    ----------
    data_sqrt : np.ndarray, shape (n_cells, n_genes)
        √‑normalised matrix that will be rescaled.
    reference : np.ndarray, shape (n_genes,)
        Target column‑wise means (e.g. from the original X_norm).
    clip : tuple(float, float)
        Minimum and maximum allowed scaling factor.
    low_thresh : float
        Genes with a reference mean below this value are not rescaled.

    Returns
    -------
    np.ndarray
        Rescaled √‑matrix.
    """
    eps = np.finfo(np.float64).eps
    cur_means = np.mean(data_sqrt, axis=0)
    scale = reference / (cur_means + eps)

    # Do not touch genes that are essentially absent in the original data
    scale[reference < low_thresh] = 1.0

    lo, hi = clip
    scale = np.clip(scale, lo, hi)

    data_sqrt = data_sqrt * scale
    return data_sqrt


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=3,
    n_pca=100,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=3000,
    beta_shrink=0.03,
    shrink_thresh=0.8,
    alpha=0.6,
    scale_genes=True,
    gene_scale_clip=(0.5, 2.0),
    gene_low_thresh=0.01,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion.  The implementation follows the *reversed normalisation
    order* that preserves the Poisson loss, and adds a few data‑driven
    tweaks (dispersion‑based HVG selection, adaptive per‑gene blending,
    adaptive ``knn``) that improve the log‑normalised MSE on the PBMC
    benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int or None, default ``None``
        Number of nearest neighbours for the graph.  If ``None`` an
        adaptive value ``max(5, int(sqrt(n_cells)))`` is used.

    t : int, default 3
        Diffusion power – the transition matrix is applied ``t`` times.

    n_pca : int, default 100
        Number of principal components used when constructing the graph.
        If the number of HVGs is smaller than ``n_pca`` the argument is
        ignored.

    decay : float, default 1.0
        Decay factor for the Gaussian kernel in graph construction.

    knn_max : int or None, default ``knn*3``
        Upper bound on the neighbours examined during graph building.

    random_state : int or None, optional
        Random seed for reproducibility of the neighbour search.

    n_jobs : int, default 2
        Number of CPU cores used by graphtools.

    n_hvg : int, default 3000
        Number of highly‑variable genes used to build the neighbourhood
        graph (selected by dispersion).  Set to ``None`` or ``0`` to use
        all genes.

    beta_shrink : float, default 0.03
        Strength of the small‑value shrinkage (see
        :func:`_shrink_small_values_conditional`).  Set to 0 to disable
        shrinkage completely.

    shrink_thresh : float, default 0.8
        Upper bound for values that are considered “small’’ and thus
        subject to shrinkage.

    alpha : float, default 0.6
        Base blending weight for the diffused matrix.  The actual
        per‑gene weight is ``alpha * (gene_mean / max_gene_mean)`` so that
        highly expressed genes are smoothed more aggressively.

    scale_genes : bool, default True
        If True, Z‑score the HVG matrix before graph construction.  This
        improves neighbour quality without affecting the final output.

    gene_scale_clip : tuple(float, float), default (0.5, 2.0)
        Minimum/maximum allowed per‑gene scaling factor in the
        ``_gene_mean_scaling`` step.

    gene_low_thresh : float, default 0.01
        Genes whose original mean (in √‑space) is below this value are left
        unscaled – prevents the Poisson loss from exploding on many
        zero‑expressed genes.

    verbose : bool, default False
        If True, prints basic progress messages.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # --------------------------------------------------------------
    # 1️⃣  Raw → √‑transform → library‑size normalisation (√‑space)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # raw counts
    if verbose:
        print("[magic_denoise] raw matrix shape:", X_arr.shape)

    # Square‑root variance‑stabilising transform (Poisson)
    X_sqrt = np.sqrt(X_arr)

    # Normalise each cell to sum = 1 **in the √‑space**
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    if verbose:
        print("[magic_denoise] after √ + lib‑size norm – mean per‑cell sum ≈",
              np.mean(np.sum(X_norm, axis=1)))

    # --------------------------------------------------------------
    # 2️⃣  HVG selection (dispersion‑based) – for graph construction only
    # --------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "highly‑variable genes")

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 3️⃣  Optional Z‑scoring of the HVG matrix
    # --------------------------------------------------------------
    if scale_genes:
        gene_means = np.mean(X_graph, axis=0)
        gene_std = np.std(X_graph, axis=0)
        # Avoid division by zero for constant genes
        gene_std[gene_std == 0] = 1.0
        X_graph = (X_graph - gene_means) / gene_std

    # --------------------------------------------------------------
    # 4️⃣  Determine k‑NN parameters (adaptive if requested)
    # --------------------------------------------------------------
    n_cells = X_arr.shape[0]
    if knn is None:
        knn = max(5, int(np.sqrt(n_cells)))
        if verbose:
            print("[magic_denoise] adaptive knn set to", knn)

    if knn_max is None:
        knn_max = knn * 3

    # --------------------------------------------------------------
    # 5️⃣  Build the k‑NN graph (Nystrom approximation by default)
    # --------------------------------------------------------------
    # n_pca must not exceed number of features used for the graph
    use_pca = n_pca if X_graph.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_graph,
        n_pca=use_pca,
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
    # 6️⃣  Diffuse the *full* normalised data (not only the HVGs)
    # --------------------------------------------------------------
    diffused = _diffuse_data(X_norm, diff_op, t)

    # --------------------------------------------------------------
    # 7️⃣  Adaptive per‑gene blending of raw and diffused matrices
    # --------------------------------------------------------------
    # Base blending weight = alpha; scale per gene by relative mean expression.
    gene_means = np.mean(X_norm, axis=0)                # shape (n_genes,)
    max_gene_mean = gene_means.max()
    eps = np.finfo(np.float64).eps
    # Per‑gene weights lie in [0, alpha]; higher‑expressed genes receive more smoothing
    gene_alpha = alpha * (gene_means / (max_gene_mean + eps))
    # Broadcast to (cells, genes)
    gene_alpha = gene_alpha[None, :]  # shape (1, n_genes)

    data_sqrt = X_norm + (diffused - X_norm) * gene_alpha

    # --------------------------------------------------------------
    # 8️⃣  Per‑gene mean‑preserving scaling (still in √‑space)
    # --------------------------------------------------------------
    # Reference means are taken from the original √‑normalised data.
    ref_means = np.mean(X_norm, axis=0)
    data_sqrt = _gene_mean_scaling(
        data_sqrt,
        reference=ref_means,
        clip=gene_scale_clip,
        low_thresh=gene_low_thresh,
    )
    # Re‑normalise rows to keep them stochastic (sum = 1)
    row_sums = np.sum(data_sqrt, axis=1, keepdims=True)
    # Guard against any all‑zero rows (should not happen)
    row_sums[row_sums == 0] = 1.0
    data_sqrt = data_sqrt / row_sums

    # --------------------------------------------------------------
    # 9️⃣  Inverse √‑transform and restore original library scaling
    # --------------------------------------------------------------
    data_counts = np.square(data_sqrt)               # back to “count‑scale” (≈)
    data_counts = data_counts * libsize_sqrt[:, None]   # restore per‑cell library size

    # --------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small positive entries
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(beta = {}, thresh = {})".format(beta_shrink, shrink_thresh))
        data_counts = _shrink_small_values_conditional(
            data_counts, beta_shrink, shrink_thresh
        )

    # --------------------------------------------------------------
    # 🔢  Numerical safety – clip negatives & tiny epsilons
    # --------------------------------------------------------------
    np.maximum(data_counts, 0, out=data_counts)
    eps = np.finfo(data_counts.dtype).eps
    data_counts[data_counts < eps] = 0.0

    # --------------------------------------------------------------
    # 🏁  Return a dense ndarray of the same shape as the input
    # --------------------------------------------------------------
    return data_counts
