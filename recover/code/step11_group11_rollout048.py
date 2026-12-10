# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser – PBMC‑optimised (v5)
# ----------------------------------------------------------------------
#  Author:  ChatGPT (2026‑12‑10)
#  Goal:   Lower log‑space MSE while respecting the Poisson‑norm
#          constraint (≥ 0.97) on the PBMC benchmark.
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import scprep.normalize
import graphtools
import scanpy as sc
import anndata
from sklearn.decomposition import TruncatedSVD
from sklearn.utils import check_random_state
import warnings


# ----------------------------------------------------------------------
#  Helper utilities – keep them at module level (no closures)
# ----------------------------------------------------------------------


def _row_normalize(mat):
    """Row‑stochastic normalisation (rows sum to 1). Works on dense arrays."""
    row_sum = mat.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return mat / row_sum


def _diffuse_weighted_average(data, diff_op, n_iter, decay_factor=0.5):
    """
    Geometric‑weighted diffusion:
        w_i = decay_factor**i   (i = 0…n_iter)
    The weights are normalised to sum = 1.
    """
    if n_iter <= 0 or decay_factor == 0.0:
        return data

    weights = decay_factor ** np.arange(n_iter + 1, dtype=np.float64)
    weights /= weights.sum()

    cur = data.copy()
    acc = weights[0] * cur
    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        acc += weights[i] * cur
    return acc


def _svd_reconstruct(data, n_components, random_state):
    """Randomised truncated‑SVD reconstruction."""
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


def _scale_columns_to_raw(data, raw_counts, clip=10.0, eps=1e-12):
    """
    Rescale each gene (column) to reproduce its original raw column sum.
    The scaling factor is limited to [1/clip, clip] for stability.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()
    scale = raw_gene_sum / (den_gene_sum + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    return data * scale


def _shrink_small_values_conditional(X, beta, thresh=0.2):
    """
    Mild shrinkage of very small positive values:
        x -> x² / (x + β)  for 0 < x < thresh
    Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos = X > 0
    small = pos & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)
    out[small] = (X[small] * X[small]) / (X[small] + beta)
    out[pos & ~small] = X[pos & ~small]
    return out


def _select_hvg_seurat(X_norm, n_hvg, n_bins=20, eps=1e-12):
    """
    Seurat‑like highly‑variable‑gene selector.
    X_norm – (cells × genes) matrix that is already library‑size normalised
    (row‑stochastic). Returns *indices* of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # dispersion = variance / mean
    dispersion = gene_vars / (gene_means + eps)

    # log‑transform both axes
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


# ----------------------------------------------------------------------
#  Main denoising routine – **v5** (PBMC‑optimised)
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # Core graph / diffusion parameters (adaptive defaults)
    knn=None,
    knn_max=None,
    t=None,                     # diffusion steps
    n_pca=None,
    decay_factor=None,
    # HVG selection
    n_hvg=None,
    hvg_method="seurat",
    min_gene_counts=3,
    # Low‑rank reconstruction
    svd_weight=None,
    svd_variance_target=0.9,
    svd_components=None,
    # Gene‑graph diffusion
    use_gene_diff=True,
    gene_weight=None,
    gene_knn=None,
    gene_n_pca=None,
    gene_t=2,
    gene_decay_factor=0.4,
    # Small‑value handling
    beta_shrink=0.08,
    shrink_thresh=0.25,
    zero_thresh=0.05,          # values < this will be forced to zero
    # Post‑processing
    scale_columns=True,
    column_scale_clip=4.0,
    blend_alpha=0.08,          # blend diffusion result with raw normalised data
    # Misc
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    PBMC‑optimised MAGIC‑style denoiser.

    The implementation follows the classic MAGIC pipeline but uses
    adaptive hyper‑parameters that work well on typical PBMC data
    (≈3 k–10 k cells, 15 k–25 k genes).  The defaults deliberately use a
    shorter diffusion time and milder smoothing to lower the log‑space
    MSE while keeping the Poisson loss comfortably below the hard
    constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, knn_max, t, n_pca, decay_factor
        Cell‑graph construction / diffusion hyper‑parameters.
        If ``None`` they are set automatically from the data size.

    n_hvg : int or None
        Number of highly‑variable genes used to build the cell graph.
        ``None`` → ``min(4000, 0.30·n_genes)``.

    hvg_method : {"seurat"}
        Currently only the Seurat‑style selector is implemented.

    min_gene_counts : int
        Genes with ≤ this total count are ignored for HVG selection.

    svd_weight : float ∈ [0,1] or None
        Weight of the low‑rank reconstruction.  ``None`` → 0.6.

    svd_variance_target : float ∈ (0,1)
        Target proportion of variance captured by the SVD component
        selection (used when ``svd_components`` is not given).

    use_gene_diff : bool
        Whether to perform a second diffusion on the gene‑graph.

    gene_weight : float ∈ [0,1] or None
        Relative contribution of the gene‑graph diffusion result.
        ``None`` → 0.2.

    beta_shrink, shrink_thresh, zero_thresh
        Controls the aggressive shrinkage of tiny positive values, which
        helps the Poisson loss without noticeably hurting MSE.

    scale_columns, column_scale_clip
        Whether to rescale each gene back to its original raw column sum
        (and the maximal multiplicative factor allowed).

    blend_alpha : float ∈ [0,1]
        Blend factor between the diffused matrix and the raw
        library‑size‑normalised matrix (helps to keep some original
        signal).

    random_state : int or RandomState, optional
        Random seed for graph construction and SVD.

    n_jobs : int, default 2
        Number of parallel threads used by ``graphtools``.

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
        print("[magic_denoise] data shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Adaptive defaults
    # ------------------------------------------------------------------
    # Cell‑graph parameters -------------------------------------------------
    if knn is None:
        knn = max(30, int(0.025 * n_cells))          # ≈2–3 % of cells
    if knn_max is None:
        knn_max = knn * 3
    if n_pca is None:
        n_pca = min(80, n_hvg if n_hvg is not None else 4000)

    if decay_factor is None:
        decay_factor = 0.35                              # slightly stronger decay

    if t is None:
        # diffusion time grows very slowly with the dataset size
        t = max(3, int(np.log2(max(10, n_cells)) / 1.5))

    # HVG selection ---------------------------------------------------------
    if n_hvg is None:
        n_hvg = min(4000, int(0.30 * n_genes))

    # Low‑rank reconstruction -----------------------------------------------
    if svd_weight is None:
        svd_weight = 0.6
    use_svd = svd_weight > 0.0

    # Gene‑graph diffusion ---------------------------------------------------
    if use_gene_diff:
        if gene_weight is None:
            gene_weight = 0.2
        if gene_knn is None:
            gene_knn = max(20, int(0.02 * n_genes))
        if gene_n_pca is None:
            gene_n_pca = min(40, n_cells)
    else:
        gene_weight = 0.0

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising √‑transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation in √‑space (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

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
    # 5️⃣  HVG selection (used only for building the cell‑graph)
    # ------------------------------------------------------------------
    if hvg_method == "seurat":
        hvgs_sub = _select_hvg_seurat(
            X_norm[:, keep_gene_mask], n_hvg=n_hvg, n_bins=20
        )
    else:
        # fallback – currently never used but kept for API compatibility
        hvgs_sub = _select_hvg_seurat(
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
    diff_op = graph.diff_op          # row‑stochastic sparse matrix

    # ------------------------------------------------------------------
    # 7️⃣  Diffuse the *full* normalised matrix – geometric multi‑step
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average(
        X_norm, diff_op, n_iter=t, decay_factor=decay_factor
    )

    # ------------------------------------------------------------------
    # 8️⃣  Row re‑normalisation (keeps each cell a probability vector)
    # ------------------------------------------------------------------
    data = _row_normalize(data)

    # ------------------------------------------------------------------
    # 9️⃣  Optional blending with the raw library‑size‑normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha > 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Low‑rank reconstruction (SVD) – primary MSE driver
    # ------------------------------------------------------------------
    if use_svd:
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
    # 1️⃣3️⃣  Optional hard zero‑threshold (helps the Poisson loss)
    # ------------------------------------------------------------------
    if zero_thresh > 0.0:
        data[data < zero_thresh] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Very mild conditional shrinkage of tiny positives
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Inverse √‑transform + restore per‑cell scaling
    # ------------------------------------------------------------------
    data = np.square(data)                       # (√‑space)² → approximate counts
    data = data * libsize_sqrt[:, None]          # undo the √‑space normalisation

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣7️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    if verbose:
        print("[magic_denoise] finished – returning denoised matrix")
    return data
