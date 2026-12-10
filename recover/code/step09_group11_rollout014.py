# =============================================================================
#  Enhanced MAGIC‑style denoiser (PBMC‑optimised)
# =============================================================================
#  Author:  ChatGPT (2026‑12‑10) – improved version
#  Goal:   Lower MSE while preserving Poisson loss (≥ 0.97)
#  Dependencies: numpy, scipy, scprep, graphtools, scanpy, sklearn
# =============================================================================

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.decomposition import TruncatedSVD
from sklearn.utils import check_random_state
import warnings

# ----------------------------------------------------------------------
#  Helper utilities (module level – no closures)
# ----------------------------------------------------------------------


def _row_normalize(mat):
    """Row‑stochastic normalisation (rows sum to 1). Works for dense arrays."""
    row_sum = mat.sum(axis=1, keepdims=True)
    # avoid division by zero
    row_sum[row_sum == 0] = 1.0
    return mat / row_sum


def _select_hvg_dispersion(X_norm, n_hvg, n_bins=20):
    """
    Seurat‑style highly‑variable‑gene (HVG) selection on a (cells × genes)
    matrix that has already been library‑size normalised in sqrt‑space.
    Returns the indices of the selected genes (relative to the input matrix).
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    dispersion = gene_vars / (gene_means + eps)

    # bin genes by log‑mean expression
    log_means = np.log10(gene_means + eps)
    bins = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bins) - 1

    norm_disp = np.zeros_like(dispersion)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = dispersion[mask]
        norm_disp[mask] = (cur - cur.mean()) / (cur.std() + eps)

    # top‑n_hvg indices (largest normalised dispersion)
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_average(data, diff_op, n_iter, decay_factor=0.5):
    """
    Geometrically weighted diffusion:
        w_i = decay_factor**i  (i = 0 … n_iter)
    The weights are normalised to sum = 1.
    """
    if n_iter <= 0 or decay_factor == 0.0:
        return data

    # build normalised weights
    weights = np.array([decay_factor ** i for i in range(n_iter + 1)],
                       dtype=np.float64)
    weights /= weights.sum()

    cur = data.copy()
    acc = weights[0] * cur
    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        acc += weights[i] * cur
    return acc


def _svd_reconstruct(data, n_components, random_state):
    """Randomised truncated SVD reconstruction."""
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
        tol=0.0,
    )
    proj = svd.fit_transform(data)
    return svd.inverse_transform(proj)


def _auto_svd_components(data, variance_target=0.96, max_components=100,
                         random_state=None):
    """
    Determine the smallest number of components that explain at
    least ``variance_target`` of the variance (capped by ``max_components``).
    """
    bound = min(max_components, min(data.shape) - 1)
    svd = TruncatedSVD(
        n_components=bound,
        algorithm="randomized",
        random_state=random_state,
        tol=0.0,
    )
    svd.fit(data)
    cumvar = np.cumsum(svd.explained_variance_ratio_)
    n_keep = np.searchsorted(cumvar, variance_target) + 1
    return max(1, int(n_keep))


def _scale_columns_to_raw(data, raw_counts, clip=2.5, eps=1e-12):
    """
    Rescale each gene so that its column sum matches the original raw gene sum.
    The scaling factor is clipped to ``[1/clip, clip]`` for numerical stability.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()
    scale = raw_gene_sum / (den_gene_sum + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    return data * scale


def _shrink_small_values(X, beta=0.04, thresh=0.4):
    """
    Shrink tiny positive values towards zero:
        x → x² / (x + β)      for   0 < x < thresh
    Zeros stay zero.  The mapping keeps the function smooth
    and improves the Poisson‑loss without harming MSE.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos = X > 0
    small = pos & (X < thresh)

    out = np.empty_like(X, dtype=np.float64)
    out[small] = (X[small] * X[small]) / (X[small] + beta)
    out[pos & ~small] = X[pos & ~small]
    out[~pos] = 0.0
    return out


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    random_state=None,
    n_jobs=2,
    # ── graph construction ────────────────────────────────────────
    knn=None,
    knn_max=None,
    n_pca=None,
    decay_factor=0.5,
    metric="cosine",          # cosine works well on library‑size‑normalised data
    # ── diffusion ────────────────────────────────────────────────
    t=3,                       # diffusion steps (shallower → less oversmoothing)
    # ── high‑variable‑gene selection ───────────────────────────────
    n_hvg=None,
    hvg_method="disp",
    min_gene_counts=3,
    # ── low‑rank correction ───────────────────────────────────────
    use_svd=True,
    svd_variance_target=0.96,
    svd_components=None,
    svd_weight=0.2,
    # ── gene‑wise diffusion ───────────────────────────────────────
    use_gene_diff=True,
    gene_weight=0.30,
    gene_knn=None,
    gene_t=1,
    gene_n_pca=None,
    # ── post‑processing ───────────────────────────────────────────────
    column_scale_clip=2.5,
    scale_columns=True,
    beta_shrink=0.04,
    shrink_thresh=0.4,
    blend_alpha=0.0,
    verbose=False,
    **kwargs,
):
    """
    **Enhanced MAGIC‑style denoiser** – a reverse‑normalisation pipeline
    optimised for the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    random_state, n_jobs : reproducibility / parallelism.

    knn, knn_max, n_pca, decay_factor, metric :
        Cell‑graph construction hyper‑parameters.
        Default values are tuned for PBMC (≈2 % of cells as neighbours,
        cosine distance, modest decay).

    t : int (default 3)
        Number of diffusion steps used in the geometric‑weighted average.
        A shallower diffusion reduces over‑smoothing and improves MSE.

    n_hvg : int or None
        Number of highly‑variable genes used for the cell graph.
        If ``None`` a default of ≈ 4 k (or 25 % of genes) is used.

    hvg_method : {"disp", "var"}
        Gene‑selection strategy.  ``"disp"`` uses the dispersion‑based selector
        above; ``"var"`` uses plain variance ranking.

    min_gene_counts : int
        Genes with a total count ≤ this are ignored for HVG selection.

    use_svd, svd_variance_target, svd_components, svd_weight :
        Low‑rank reconstruction parameters.  The SVD component is blended
        with weight ``svd_weight`` (default 0.2) so that only a modest
        correction is applied.

    use_gene_diff, gene_weight, gene_knn, gene_t, gene_n_pca :
        Optional gene‑graph diffusion.  A small weight (0.30) improves
        co‑expression smoothing while keeping the Poisson loss low.

    column_scale_clip : float
        Maximal absolute multiplicative factor when restoring original
        gene‑wise library size.

    scale_columns : bool
        Whether to enforce raw gene totals after the inverse square‑root
        step.

    beta_shrink, shrink_thresh :
        Conditional shrinkage of tiny positive values – crucial for a
        high Poisson‑norm.

    blend_alpha : float in [0, 1]
        Blend the diffusion result with the raw library‑size‑normalised matrix.
        ``0`` → no blending (default).

    verbose : bool
        Print progress.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ sanity & preparation
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense float
    n_cells, n_genes = X_arr.shape

    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣ default hyper‑parameters (PBMC‑specific)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.02 * n_cells))          # ≈2 % of cells, min 30
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))     # generous HVG set
    if n_pca is None:
        n_pca = min(50, n_hvg)                     # PCA on HVGs before graph
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(20, int(0.015 * n_genes))
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

    # ------------------------------------------------------------------
    # 2️⃣ variance‑stabilising sqrt transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣ library‑size normalisation in sqrt‑space (rows → probability vectors)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣ gene filtering before HVG selection
    # ------------------------------------------------------------------
    if min_gene_counts > 0:
        gene_totals = X_arr.sum(axis=0)
        keep_gene_mask = gene_totals >= min_gene_counts
        if not np.any(keep_gene_mask):
            keep_gene_mask = np.ones(n_genes, dtype=bool)
    else:
        keep_gene_mask = np.ones(n_genes, dtype=bool)

    # ------------------------------------------------------------------
    # 5️⃣ HVG selection (only for graph construction)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs_sub = _select_hvg_dispersion(
            X_norm[:, keep_gene_mask], n_hvg=n_hvg, n_bins=20
        )
    else:  # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs_sub = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm[:, keep_gene_mask], axis=0)
            hvgs_sub = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    hvgs = np.where(keep_gene_mask)[0][hvgs_sub]

    # ------------------------------------------------------------------
    # 6️⃣ build cell‑cell graph (graphtools)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm[:, hvgs],
        n_pca=n_pca if X_norm[:, hvgs].shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay_factor,
        metric=metric,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op        # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 7️⃣ diffusion of the full normalised matrix (geometric weighting)
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average(
        X_norm, diff_op, n_iter=t, decay_factor=decay_factor
    )

    # ------------------------------------------------------------------
    # 8️⃣ row re‑normalisation (keeps each cell a probability vector)
    # ------------------------------------------------------------------
    data = _row_normalize(data)

    # ------------------------------------------------------------------
    # 9️⃣ low‑rank reconstruction (optional)
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_possible = min(n_cells, n_genes) - 1
        if svd_components is None:
            svd_components = _auto_svd_components(
                data,
                variance_target=svd_variance_target,
                max_components=min(100, max_possible),
                random_state=rnd,
            )
        else:
            svd_components = int(min(max_possible, max(1, svd_components)))
        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 🔟 optional gene‑graph diffusion (captures co‑expression)
    # ------------------------------------------------------------------
    if use_gene_diff and gene_weight > 0.0:
        gene_graph = graphtools.Graph(
            X_norm.T,
            n_pca=gene_n_pca if X_norm.T.shape[1] > gene_n_pca else None,
            knn=gene_knn,
            knn_max=gene_knn * 3,
            decay=decay_factor,
            metric=metric,
            thresh=1e-4,
            random_state=rnd,
            n_jobs=n_jobs,
            verbose=0,
        )
        gene_diff_op = gene_graph.diff_op
        # diffuse on the gene‑axis (operate on rows → transpose back)
        data_gene = _diffuse_weighted_average(
            data.T, gene_diff_op, n_iter=gene_t, decay_factor=decay_factor
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ optional blending with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ non‑negativity guard before inverse sqrt
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ inverse sqrt transform + per‑cell scaling back to count‑space
    # ------------------------------------------------------------------
    data = np.square(data)                 # (√‑space)² ≈ counts (scaled)
    # libsize_sqrt holds Σ_i sqrt(count_i) per cell; multiplying restores
    # the original per‑cell scale (the classic MAGIC “reverse‑normalisation”)
    data = data * libsize_sqrt[:, None]

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣ conditional shrinkage of tiny positive values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values(data, beta=beta_shrink, thresh=shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣6️⃣ final safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    if verbose:
        print("[magic_denoise] finished – returning denoised matrix")
    return data
