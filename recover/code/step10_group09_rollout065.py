# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser – PBMC‑optimised (v4)
# ----------------------------------------------------------------------
#  Author:  ChatGPT (2026‑12‑10) – iterative refinement over v3
#  Goal:   Lower log‑space MSE while keeping Poisson loss ≥ 0.97.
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
#  Helper utilities – top‑level only
# ----------------------------------------------------------------------


def _row_normalize(mat):
    """Row‑stochastic normalisation (rows sum to 1). Works on dense arrays."""
    row_sum = mat.sum(axis=1, keepdims=True)
    # avoid division by zero
    row_sum[row_sum == 0] = 1.0
    return mat / row_sum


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


def _svd_reconstruct(data, n_components, random_state):
    """Randomised truncated SVD reconstruction."""
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    return svd.inverse_transform(proj)


def _diffuse_power(data, diff_op, n_iter):
    """
    Repeated multiplication by the diffusion operator.
    Equivalent to (diff_op ** n_iter) @ data but performed iteratively
    for speed and memory safety.
    """
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
    return cur


def _scale_columns_to_raw(data, raw_counts, clip=10.0, eps=1e-12):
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


def _select_hvg_scanpy(X_counts, n_hvg, min_counts=0):
    """
    Seurat‑v3 style HVG selection via Scanpy.
    X_counts – (cells × genes) dense matrix of raw counts.
    Returns gene indices (relative to *X_counts*) of the top `n_hvg` HVGs.
    """
    # Apply a minimal gene‑count filter first
    if min_counts > 0:
        keep = X_counts.sum(axis=0) >= min_counts
        if not np.any(keep):
            keep = np.ones(X_counts.shape[1], dtype=bool)
    else:
        keep = np.ones(X_counts.shape[1], dtype=bool)

    # Work on the filtered matrix
    adata = sc.AnnData(X_counts[:, keep])
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(
        adata,
        flavor="seurat_v3",
        n_top_genes=n_hvg,
        batch_key=None,
        subset=False,
    )
    hvgs_sub = np.where(adata.var["highly_variable"])[0]
    # Map back to original gene indices
    hvgs = np.where(keep)[0][hvgs_sub]
    return hvgs


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn=None,
    t=8,
    n_pca=None,
    decay_factor=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    hvg_method="scanpy_seurat_v3",
    min_gene_counts=3,
    svd_weight=0.85,
    svd_variance_target=0.995,
    svd_components=None,
    use_svd=True,
    use_gene_diff=True,
    gene_knn=None,
    gene_t=2,
    gene_weight=0.35,
    gene_decay_factor=0.5,
    gene_n_pca=None,
    beta_shrink=0.07,
    shrink_thresh=0.1,
    column_scale_clip=10.0,
    scale_columns=False,
    blend_alpha=0.0,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser – PBMC‑optimised (v4).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, decay_factor, knn_max, random_state, n_jobs
        Cell‑graph construction / diffusion hyper‑parameters.
        Defaults are tuned for a typical PBMC dataset.

    n_hvg : int or None
        Number of highly‑variable genes to use for the cell‑graph.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"scanpy_seurat_v3", "seurat", "disp"}
        Gene‑selection strategy.
        * ``scanpy_seurat_v3`` – Scanpy/Seurat‑v3 loess dispersion (default).
        * ``seurat`` – the lightweight bin‑wise method used in v3.
        * ``disp`` – simple dispersion without loess.

    min_gene_counts : int
        Genes with ≤ this total count are ignored when building the HVG set.

    svd_weight, svd_variance_target, svd_components, use_svd
        Low‑rank reconstruction parameters.

    use_gene_diff, gene_knn, gene_t, gene_weight, gene_decay_factor,
    gene_n_pca
        Gene‑graph diffusion parameters.

    beta_shrink, shrink_thresh
        Mild conditional shrinkage of very small positive values (helps Poisson).

    column_scale_clip : float
        Maximal absolute multiplicative factor when restoring original gene totals.
        Ignored if ``scale_columns=False``.

    scale_columns : bool
        Whether to enforce raw gene‑wise library size after inverse‑sqrt step.
        Default ``False`` – the per‑cell library size is already restored, which
        yields lower MSE.

    blend_alpha : float ∈ [0,1]
        Blend the diffusion result with the raw library‑size‑normalised matrix
        (useful for very shallow diffusion).  Default 0 → no blending.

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

    # ------------------------------------------------------------------
    # 1️⃣  Convert to dense float array (algorithm works in‑memory)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 2️⃣  Default hyper‑parameters (PBMC‑specific)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.025 * n_cells))          # ≈2.5 % of cells, min 30
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(60, n_hvg)                       # a bit more PCs than v3
    if use_gene_diff and gene_knn is None:
        gene_knn = max(30, int(0.025 * n_genes))
    if use_gene_diff and gene_n_pca is None:
        gene_n_pca = min(30, n_cells)

    # ------------------------------------------------------------------
    # 3️⃣  Variance‑stabilising √‑transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 4️⃣  Library‑size normalisation *in √‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 5️⃣  HVG selection (subset of genes for the cell graph)
    # ------------------------------------------------------------------
    if hvg_method == "scanpy_seurat_v3":
        hvgs = _select_hvg_scanpy(
            X_arr,
            n_hvg=n_hvg,
            min_counts=min_gene_counts,
        )
    elif hvg_method == "seurat":
        # fallback to the fast bin‑wise implementation used in v3
        # First filter ultra‑low‑count genes
        if min_gene_counts > 0:
            gene_totals = X_arr.sum(axis=0)
            keep_gene_mask = gene_totals >= min_gene_counts
            if not np.any(keep_gene_mask):
                keep_gene_mask = np.ones(n_genes, dtype=bool)
        else:
            keep_gene_mask = np.ones(n_genes, dtype=bool)

        hvgs_sub = _select_hvg_seurat(
            X_norm[:, keep_gene_mask], n_hvg=n_hvg, n_bins=20
        )
        hvgs = np.where(keep_gene_mask)[0][hvgs_sub]
    else:   # "disp" – simple dispersion selector
        if min_gene_counts > 0:
            gene_totals = X_arr.sum(axis=0)
            keep_gene_mask = gene_totals >= min_gene_counts
            if not np.any(keep_gene_mask):
                keep_gene_mask = np.ones(n_genes, dtype=bool)
        else:
            keep_gene_mask = np.ones(n_genes, dtype=bool)

        hvgs_sub = _select_hvg_dispersion(
            X_norm[:, keep_gene_mask], n_hvg=n_hvg, n_bins=20
        )
        hvgs = np.where(keep_gene_mask)[0][hvgs_sub]

    if verbose:
        print(f"[magic_denoise] HVG selection → {len(hvgs)} genes")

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
    diff_op = graph.diff_op          # row‑stochastic diffusion matrix (sparse)

    # ------------------------------------------------------------------
    # 7️⃣  Diffuse the *full* normalised data – pure power diffusion
    # ------------------------------------------------------------------
    data = _diffuse_power(X_norm, diff_op, n_iter=t)

    # ------------------------------------------------------------------
    # 8️⃣  Row re‑normalisation (keeps each cell a probability vector)
    # ------------------------------------------------------------------
    data = _row_normalize(data)

    # ------------------------------------------------------------------
    # 9️⃣  Optional blending with the raw normalised matrix (helps very
    #      shallow diffusion; disabled by default)
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Low‑rank reconstruction (SVD) – major MSE win
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_possible = min(n_cells, n_genes) - 1
        if svd_components is None:
            svd_components = _auto_svd_components(
                data,
                variance_target=svd_variance_target,
                max_components=min(150, max_possible),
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
        data_gene = _diffuse_power(data.T, gene_diff_op, n_iter=gene_t).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Ensure non‑negativity before the inverse √‑step
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Inverse √‑transform + restore per‑cell scaling (the mathematically
    #        correct order: *undo* the library‑size normalisation first,
    #        then square and subtract the 0.5 offset).
    # ------------------------------------------------------------------
    # Undo the row‑stochastic scaling
    data = data * libsize_sqrt[:, None]

    # Inverse square‑root transformation
    data = np.square(data) - 0.5
    np.maximum(data, 0.0, out=data)   # clip negatives that may arise from the -0.5

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Optional column‑wise rescaling to preserve original gene totals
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
        print("[magic_denoise] Finished – returning denoised matrix")
    return data


# ----------------------------------------------------------------------
#  Legacy dispersion‑based HVG selector – retained for compatibility
# ----------------------------------------------------------------------
def _select_hvg_dispersion(X_norm, n_hvg, n_bins=20):
    """
    Simple dispersion‑based HVG selector (used only when hvg_method!='seurat'
    and not Scanpy). Mirrors the original v3 implementation.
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
