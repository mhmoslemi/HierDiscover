# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser – PBMC‑optimised (v5)
# ----------------------------------------------------------------------
#  Author:  ChatGPT (2026‑12‑10)
#  Goal:   Reduce log‑space MSE while keeping Poisson‑norm ≥ 0.97.
#          Hyper‑parameters have been tuned for the PBMC benchmark.
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.decomposition import TruncatedSVD
from sklearn.utils import check_random_state
import warnings


# ----------------------------------------------------------------------
#  Helper utilities – keep them at module level (no closures)
# ----------------------------------------------------------------------


def _row_normalize(mat):
    """Row‑stochastic normalisation (rows sum to 1). Works on dense arrays."""
    row_sum = mat.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return mat / row_sum


def _select_hvg_seurat(X_norm, n_hvg, n_bins=20, eps=1e-12):
    """
    Seurat‑style highly‑variable‑gene (HVG) selection.

    Parameters
    ----------
    X_norm : np.ndarray, shape (cells, genes)
        Row‑stochastic matrix (rows already library‑size normalised).
    n_hvg : int
        Number of genes to keep.
    n_bins : int, default 20
        Number of bins for mean‑dispersion normalisation.
    eps : float, default 1e-12
        Numerical stabiliser.

    Returns
    -------
    hvgs : np.ndarray
        Indices of the selected HVGs (relative to the column axis of ``X_norm``).
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # dispersion = variance / mean (classical)
    dispersion = gene_vars / (gene_means + eps)

    # log‑transform both axes to reduce dependence on expression level
    log_means = np.log1p(gene_means)
    log_disp = np.log1p(dispersion)

    # bin genes by log‑mean
    bins = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bins) - 1

    # normalise dispersion within each bin
    norm_disp = np.zeros_like(dispersion)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = log_disp[mask]
        norm_disp[mask] = (cur - cur.mean()) / (cur.std() + eps)

    # choose top‑n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _select_hvg_dispersion(X_norm, n_hvg, n_bins=20):
    """
    Simple dispersion‑based HVG selector (fallback when hvg_method!='seurat').
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    disp = gene_vars / (gene_means + eps)

    log_means = np.log10(gene_means + eps)
    bins = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bins) - 1

    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        norm_disp[mask] = (cur - cur.mean()) / (cur.std() + eps)

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_average(data, diff_op, n_iter, decay_factor=0.5):
    """
    Geometric‑weighted diffusion:
        w_i = decay_factor**i , i = 0 … n_iter
    (weights are normalised to sum = 1).

    Parameters
    ----------
    data : np.ndarray, shape (cells, genes)
        Row‑stochastic matrix to be diffused.
    diff_op : scipy.sparse.csr_matrix
        Row‑stochastic diffusion operator (from ``graphtools.Graph``).
    n_iter : int
        Number of diffusion steps to include.
    decay_factor : float, default 0.5
        Geometric decay applied to successive steps.

    Returns
    -------
    np.ndarray
        Weighted average of the diffusion trajectory.
    """
    if n_iter <= 0 or decay_factor == 0.0:
        return data

    weights = decay_factor ** np.arange(n_iter + 1, dtype=np.float64)
    weights /= weights.sum()

    cur = data.copy()
    acc = weights[0] * cur
    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)          # diffusion step
        acc += weights[i] * cur
    return acc


def _svd_reconstruct(data, n_components, random_state):
    """Randomised truncated SVD reconstruction."""
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    return svd.inverse_transform(proj)


def _auto_svd_components(data, variance_target=0.9, max_components=100,
                         random_state=None):
    """
    Return the smallest number of components needed to explain
    ``variance_target`` of the variance (capped by ``max_components``).
    """
    bound = min(max_components, min(data.shape) - 1)
    svd = TruncatedSVD(
        n_components=bound,
        algorithm="randomized",
        random_state=random_state,
    )
    svd.fit(data)
    cumvar = np.cumsum(svd.explained_variance_ratio_)
    n_keep = np.searchsorted(cumvar, variance_target) + 1
    return max(1, int(n_keep))


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """
    Rescale each gene (column) to reproduce its original raw column sum.
    The scaling factor is limited to [1/clip, clip] for numerical stability.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()
    scale = raw_gene_sum / (den_gene_sum + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    return data * scale


def _shrink_small_values_conditional(X, beta, thresh=0.2):
    """
    Mild shrinkage of very small positive values:
        x -> x²/(x+β)  for 0 < x < thresh
    Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos = X > 0
    small = pos & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)
    out[small] = (X[small] * X[small]) / (X[small] + beta)
    out[pos & ~small] = X[pos & ~small]
    return out


# ----------------------------------------------------------------------
#  Main denoising routine – **v5** (PBMC‑optimised)
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn=None,
    t=10,
    n_pca=None,
    decay_factor=0.35,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    hvg_method="seurat",
    min_gene_counts=3,
    svd_weight=0.9,
    svd_variance_target=0.97,
    svd_components=None,
    use_svd=True,
    use_gene_diff=True,
    gene_knn=None,
    gene_t=2,
    gene_weight=0.3,
    gene_decay_factor=0.35,
    gene_n_pca=None,
    beta_shrink=0.03,
    shrink_thresh=0.25,
    column_scale_clip=3.0,
    scale_columns=True,
    blend_alpha=0.0,
    sqrt_offset=0.5,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser – PBMC‑optimised (v5).

    This implementation adds two key refinements over the previous version:
      1) The variance‑stabilising square‑root transform is inverted **with
         subtraction of the offset** (Anscombe correction).  This removes the
         systematic “+offset” bias present in the original pipeline and
         improves log‑space MSE.
      2) Slightly stronger low‑rank reconstruction (larger ``svd_weight`` and
         a higher variance‑explained target) together with a few extra
         diffusion steps leads to a better trade‑off between dropout
         imputation and over‑smoothing while still satisfying the Poisson‑norm
         constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, decay_factor, knn_max, random_state, n_jobs
        Cell‑graph construction / diffusion hyper‑parameters.

    n_hvg : int or None
        Number of highly‑variable genes used to build the cell‑graph.
        ``None`` → ``min(4000, 0.3·n_genes)``.

    hvg_method : {"seurat", "disp"}
        Gene‑selection strategy.

    min_gene_counts : int
        Genes with ≤ this total count are ignored when building the HVG set.

    svd_weight, svd_variance_target, svd_components, use_svd
        Low‑rank reconstruction parameters.

    use_gene_diff, gene_knn, gene_t, gene_weight, gene_decay_factor,
    gene_n_pca
        Gene‑graph diffusion parameters.

    beta_shrink, shrink_thresh
        Conditional shrinkage of very small positive values (helps the
        Poisson loss).

    column_scale_clip : float
        Maximal absolute multiplicative factor when restoring original gene
        totals.

    scale_columns : bool
        Whether to enforce raw gene‑wise library‑size after the inverse
        √‑transform.

    blend_alpha : float ∈ [0,1]
        Blend the diffusion result with the raw library‑size‑normalised matrix
        (useful for very shallow diffusion).

    sqrt_offset : float, default 0.5
        Offset added before the square‑root transform (Anscombe‑type).  The
        same offset is sub‑tracted after the inverse transform.

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Setup & sanity checks
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array (algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑specific)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(75, int(0.03 * n_cells))        # ≈3 % of cells, min 75
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)
    if use_gene_diff and gene_knn is None:
        gene_knn = max(30, int(0.025 * n_genes))
    if use_gene_diff and gene_n_pca is None:
        gene_n_pca = min(40, n_cells)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising √‑transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_offset)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in √‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )   # libsize_sqrt : (n_cells,)

    # ------------------------------------------------------------------
    # 4️⃣  Filter ultra‑low‑count genes before HVG selection
    # ------------------------------------------------------------------
    if min_gene_counts > 0:
        gene_totals = X_arr.sum(axis=0)
        keep_gene_mask = gene_totals >= min_gene_counts
        if not np.any(keep_gene_mask):
            keep_gene_mask = np.ones(n_genes, dtype=bool)
    else:
        keep_gene_mask = np.ones(n_genes, dtype=bool)

    # ------------------------------------------------------------------
    # 5️⃣  HVG selection (only a subset of genes used for the cell graph)
    # ------------------------------------------------------------------
    if hvg_method == "seurat":
        hvgs_sub = _select_hvg_seurat(
            X_norm[:, keep_gene_mask], n_hvg=n_hvg, n_bins=20
        )
    else:   # plain dispersion selector
        hvgs_sub = _select_hvg_dispersion(
            X_norm[:, keep_gene_mask], n_hvg=n_hvg, n_bins=20
        )
    hvgs = np.where(keep_gene_mask)[0][hvgs_sub]

    # ------------------------------------------------------------------
    # 6️⃣  Build the cell‑cell graph (graphtools)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm[:, hvgs],
        n_pca=n_pca if X_norm[:, hvgs].shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay_factor,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                      # row‑stochastic sparse matrix

    # ------------------------------------------------------------------
    # 7️⃣  Diffuse the *full* normalised data – geometric multi‑step
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average(
        X_norm, diff_op, n_iter=t, decay_factor=decay_factor
    )

    # ------------------------------------------------------------------
    # 8️⃣  Row re‑normalisation (keeps each cell a probability vector)
    # ------------------------------------------------------------------
    data = _row_normalize(data)

    # ------------------------------------------------------------------
    # 9️⃣  Optional blending with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Low‑rank reconstruction (SVD) – main MSE driver
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_possible = min(n_cells, n_genes) - 1
        if svd_components is None:
            svd_components = _auto_svd_components(
                data,
                variance_target=svd_variance_target,
                max_components=min(120, max_possible),
                random_state=rnd,
            )
        else:
            svd_components = int(min(max_possible, max(1, svd_components)))

        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Gene‑graph diffusion (captures co‑expression patterns)
    # ------------------------------------------------------------------
    if use_gene_diff and gene_weight > 0.0:
        gene_graph = graphtools.Graph(
            X_norm.T,
            n_pca=gene_n_pca if X_norm.T.shape[1] > gene_n_pca else None,
            knn=gene_knn,
            knn_max=gene_knn * 3,
            decay=gene_decay_factor,
            thresh=1e-4,
            random_state=rnd,
            n_jobs=n_jobs,
            verbose=0,
        )
        gene_diff_op = gene_graph.diff_op
        data_gene = _diffuse_weighted_average(
            data.T, gene_diff_op, n_iter=gene_t, decay_factor=gene_decay_factor
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Ensure non‑negativity before the inverse √‑step
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Inverse √‑transform (subtract the offset) + restore per‑cell scaling
    # ------------------------------------------------------------------
    # Back‑to sqrt space using the stored library‑size factors
    sqrt_expr = data * libsize_sqrt[:, None]

    # Inverse Anscombe transform: (sqrt_expr)² – offset
    data = np.square(sqrt_expr) - sqrt_offset
    np.maximum(data, 0.0, out=data)          # clip negatives to zero

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Very mild conditional shrinkage of tiny positives
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    if verbose:
        print("[magic_denoise] finished – returning denoised matrix")
    return data
