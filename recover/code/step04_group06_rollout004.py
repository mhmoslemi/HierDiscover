# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoising (PBMC benchmark)
# ----------------------------------------------------------------------
#  – Anscombe variance‑stabilising transform
#  – Dispersion‑based HVG selection
#  – Gene‑specific diffusion blending
#  – Per‑gene mean‑preserving scaling
#  – Conditional shrinkage of tiny values
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings


def _anscombe_transform(X):
    """Anscombe VST: 2*sqrt(x + 3/8).  Input must be non‑negative."""
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _anscombe_inverse(Y):
    """Inverse of the Anscombe transform."""
    # (Y/2)^2 - 3/8  ; may become slightly negative because of rounding → clip later
    return (Y / 2.0) ** 2 - 3.0 / 8.0


def _select_hvg_dispersion(X_norm, n_hvg, n_bins=20, min_disp=0.5, max_disp=np.inf):
    """
    Seurat‑style highly‑variable‑gene selection on a *library‑size‑normalised*
    matrix.  Returns column indices of the selected genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (after the Anscombe transform).
    n_hvg : int
        Number of genes to keep.  If ``None`` or non‑positive all genes are kept.
    n_bins : int, default 20
        Number of bins used to normalise the dispersion.
    min_disp, max_disp : float
        Minimum / maximum allowed (normalised) dispersion.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Gene means & variances in the normalised space
    gene_means = X_norm.mean(axis=0)
    gene_vars = X_norm.var(axis=0, ddof=1)

    # Avoid division by zero
    with np.errstate(divide="ignore", invalid="ignore"):
        dispersions = gene_vars / gene_means
    dispersions[np.isnan(dispersions)] = 0.0
    dispersions[np.isinf(dispersions)] = 0.0

    # Bin genes by mean expression
    # (use percentile edges to avoid empty bins)
    bins = np.percentile(gene_means, np.linspace(0, 100, n_bins + 1))
    # Ensure unique bin edges
    bins = np.unique(bins)
    bin_idx = np.digitize(gene_means, bins, right=True) - 1

    # Normalise dispersion within each bin (z‑score)
    disp_norm = np.zeros_like(dispersions)
    for b in range(len(bins) - 1):
        mask = bin_idx == b
        if np.sum(mask) == 0:
            continue
        disp_bin = dispersions[mask]
        median = np.median(disp_bin)
        mad = np.median(np.abs(disp_bin - median))
        # Prevent division by zero
        if mad == 0:
            mad = 1.0
        disp_norm[mask] = (disp_bin - median) / mad

    # Apply user thresholds
    disp_mask = (disp_norm > min_disp) & (disp_norm < max_disp)

    # Take top‑n_hvg by normalised dispersion
    valid_idx = np.where(disp_mask)[0]
    if valid_idx.size <= n_hvg:
        return valid_idx
    top_idx = valid_idx[np.argpartition(-disp_norm[valid_idx], n_hvg - 1)[:n_hvg]]
    return np.sort(top_idx)


def _diffuse_data(data, diff_op, n_iter):
    """Repeated multiplication of ``data`` by the row‑stochastic diffusion operator."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink only very small positive entries while leaving larger entries
    untouched.  For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied;
    zeros stay zero.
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
    Scale each column to match a target column‑wise mean (``reference``).  The
    scaling factor is clipped and ignored for genes with tiny reference means.
    """
    eps = np.finfo(np.float64).eps
    cur_means = np.mean(data, axis=0)
    scale = reference / (cur_means + eps)

    # Do not touch genes that are essentially absent in the original data
    scale[reference < low_thresh] = 1.0

    lo, hi = clip
    scale = np.clip(scale, lo, hi)

    return data * scale


def magic_denoise(
    X,
    knn=10,
    t=3,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=3000,
    alpha=0.6,
    gamma=0.1,
    beta_shrink=0.05,
    shrink_thresh=0.8,
    scale_genes=True,
    gene_scale_clip=(0.5, 2.0),
    gene_low_thresh=0.01,
    use_anscombe=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced diffusion
    (MAGIC‑style) pipeline.  The implementation follows the *reversed
    normalisation order* that preserves Poisson‑loss properties and adds a
    number of refinements:

    * Anscombe variance‑stabilising transform (instead of a plain √)
    * Dispersion‑based HVG selection
    * Gene‑specific diffusion blending (α adapted per‑gene)
    * Per‑gene mean‑preserving scaling after diffusion
    * Conditional shrinkage of very small positive values

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Parameters passed to :class:`graphtools.Graph` (see its docstring).

    n_hvg : int, default 3000
        Number of highly‑variable genes used for graph construction.  Set to
        ``None`` or ``0`` to use all genes.

    alpha : float, default 0.6
        Base diffusion weight.  The *effective* weight for gene ``g`` is
        ``w_g = α·(μ_g/(μ_g+γ))`` where ``μ_g`` is the original column mean in the
        normalised space.

    gamma : float, default 0.1
        Controls how fast the gene‑specific weight approaches ``α``.  Smaller
        values give more diffusion to low‑expressed genes.

    beta_shrink, shrink_thresh
        Parameters of the conditional shrinkage step (see
        ``_shrink_small_values_conditional``).  Set ``beta_shrink=0`` to disable.

    scale_genes : bool, default True
        If true, Z‑score the HVG matrix before building the neighbour graph.

    gene_scale_clip, gene_low_thresh
        Arguments for the per‑gene mean‑preserving scaling step.

    use_anscombe : bool, default True
        Apply the Anscombe transform (recommended).  If ``False`` the simpler
        square‑root transform is used.

    verbose : bool, default False
        Print basic progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # --------------------------------------------------------------
    # 1️⃣  Raw → variance‑stabilising transform → library‑size normalisation
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # raw counts
    if verbose:
        print("[magic_denoise] raw matrix shape:", X_arr.shape)

    if use_anscombe:
        X_vst = _anscombe_transform(X_arr)         # 2*sqrt(x+3/8)
    else:
        X_vst = np.sqrt(X_arr)                     # legacy sqrt transform

    # Normalise each cell to sum = 1 in the VST space
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )
    if verbose:
        print("[magic_denoise] after VST + lib‑size norm – mean row sum ≈",
              np.mean(np.sum(X_norm, axis=1)))

    # --------------------------------------------------------------
    # 2️⃣  HVG selection (dispersion based) – for graph construction only
    # --------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "highly‑variable genes")

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 3️⃣  Optional Z‑scoring of the HVG matrix (helps neighbour search)
    # --------------------------------------------------------------
    if scale_genes:
        gene_means = np.mean(X_graph, axis=0)
        gene_std = np.std(X_graph, axis=0)
        gene_std[gene_std == 0] = 1.0
        X_graph = (X_graph - gene_means) / gene_std

    # --------------------------------------------------------------
    # 4️⃣  Build the k‑NN graph (graphtools – default Nystrom)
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
    # 5️⃣  Diffuse the *full* normalised data (not just the HVGs)
    # --------------------------------------------------------------
    diffused = _diffuse_data(X_norm, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣  Gene‑specific blending of original vs diffused matrix
    # --------------------------------------------------------------
    # Reference column means in the normalised VST space
    ref_means = np.mean(X_norm, axis=0)          # shape (n_genes,)
    # Gene‑specific weight: w_g = α·(μ_g/(μ_g+γ))
    w_gene = alpha * (ref_means / (ref_means + gamma))
    # Clip to the 0‑1 interval (numerical safety)
    w_gene = np.clip(w_gene, 0.0, 1.0)
    # Broadcast to (cells, genes)
    w = w_gene[None, :]                           # shape (1, n_genes)
    data_vst = (1.0 - w) * X_norm + w * diffused

    # --------------------------------------------------------------
    # 7️⃣  Per‑gene mean‑preserving scaling (still in VST‑space)
    # --------------------------------------------------------------
    data_vst = _gene_mean_scaling(
        data_vst,
        reference=ref_means,
        clip=gene_scale_clip,
        low_thresh=gene_low_thresh,
    )
    # Re‑normalise rows to keep the matrix stochastic (row sums = 1)
    row_sums = np.sum(data_vst, axis=1, keepdims=True)
    # Guard against degenerate rows (should not happen)
    row_sums[row_sums == 0] = 1.0
    data_vst = data_vst / row_sums

    # --------------------------------------------------------------
    # 8️⃣  Inverse VST + restoration of original library size
    # --------------------------------------------------------------
    # Undo the row‑normalisation (multiply by the original per‑cell VST library
    # size) and then invert the variance‑stabilising transform.
    data_vst_rescaled = data_vst * libsize_vst[:, None]

    if use_anscombe:
        data_counts = _anscombe_inverse(data_vst_rescaled)
    else:
        data_counts = np.square(data_vst_rescaled)   # sqrt inverse

    # --------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small positive entries
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(beta={beta_shrink}, thresh={shrink_thresh})")
        data_counts = _shrink_small_values_conditional(
            data_counts, beta_shrink, shrink_thresh
        )

    # --------------------------------------------------------------
    # 🔟  Numerical safety – clip negatives & enforce a tiny epsilon
    # --------------------------------------------------------------
    np.maximum(data_counts, 0, out=data_counts)
    eps = np.finfo(data_counts.dtype).eps
    data_counts[data_counts < eps] = 0.0

    # --------------------------------------------------------------
    # 🔚  Return a dense ndarray of the same shape as the input
    # --------------------------------------------------------------
    return data_counts
