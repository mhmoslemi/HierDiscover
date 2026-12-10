# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC‑optimised, v4)
# ----------------------------------------------------------------------
#  Author:  ChatGPT (2026‑12‑10)
#  Goal:   Reduce log‑space MSE while satisfying the Poisson constraint.
#  Strategy:
#    •  Anscombe √‑transform (2*sqrt(x+3/8)) – better variance stabilisation.
#    •  Library‑size normalisation *inside* the transformed space
#       (the “reversed‑normalisation” trick).
#    •  Seurat‑style HVG selection on the normalised data.
#    •  Larger KNN and a few more diffusion steps (t = 7) with geometric
#       weighting (decay = 0.5) → smoother operator.
#    •  Heavier low‑rank SVD reconstruction (weight = 0.85,
#       variance target = 0.99) to suppress noise.
#    •  Gene‑graph diffusion (weight = 0.30) to capture co‑expression.
#    •  Aggressive conditional shrinkage of tiny positives
#       (β = 0.25, thresh = 0.15) – drives Poisson loss down.
#    •  Column‑wise rescaling to original gene totals with a modest
#       clipping factor (10 → 5) for numerical stability.
#  Dependencies: numpy, scipy, scprep, graphtools, scanpy, sklearn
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
#  Helper utilities – kept at module level (no closures)
# ----------------------------------------------------------------------


def _row_normalize(mat):
    """Row‑stochastic normalisation (rows sum to 1). Works on dense arrays."""
    row_sum = mat.sum(axis=1, keepdims=True)
    # avoid division by zero
    row_sum[row_sum == 0] = 1.0
    return mat / row_sum


def _select_hvg_seurat(X_norm, n_hvg, n_bins=20, eps=1e-12):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection.
    X_norm – (cells × genes) matrix already library‑size normalised
    (row‑stochastic). Returns the *indices* of the selected genes.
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


def _diffuse_weighted_average(data, diff_op, n_iter, decay_factor=0.5):
    """
    Geometric‑weighted diffusion:
        w_i = decay_factor**i , i = 0 … n_iter
    (weights are normalised to sum = 1).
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


def _shrink_small_values_conditional(X, beta, thresh=0.15):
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


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # Cell‑graph hyper‑parameters
    knn=None,
    t=7,                               # more diffusion steps than the v3 baseline
    n_pca=None,
    decay_factor=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # Gene‑selection
    n_hvg=None,
    hvg_method="seurat",
    min_gene_counts=3,
    # Low‑rank reconstruction
    svd_weight=0.85,
    svd_variance_target=0.99,
    svd_components=None,
    use_svd=True,
    # Gene‑graph diffusion
    use_gene_diff=True,
    gene_knn=None,
    gene_t=1,
    gene_weight=0.30,
    gene_decay_factor=0.5,
    gene_n_pca=None,
    # Final post‑processing
    beta_shrink=0.25,
    shrink_thresh=0.15,
    column_scale_clip=5.0,
    scale_columns=True,
    blend_alpha=0.0,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser – PBMC‑optimised (v4).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).  The returned matrix has
        the same shape and contains non‑negative *float* denoised counts.

    knn, t, n_pca, decay_factor, knn_max, random_state, n_jobs
        Cell‑graph construction / diffusion hyper‑parameters.
        Defaults are tuned for a typical PBMC dataset.

    n_hvg : int or None
        Number of highly‑variable genes to use for the cell‑graph.
        ``None`` → ``min(4000, 0.25·n_genes)``.

    hvg_method : {"seurat", "disp"}
        Gene‑selection strategy. ``"seurat"`` (default) uses the
        Seurat‑style dispersion normalisation.

    min_gene_counts : int
        Genes with ≤ this total count are ignored when building the HVG set.

    svd_weight, svd_variance_target, svd_components, use_svd
        Low‑rank reconstruction parameters.

    use_gene_diff, gene_knn, gene_t, gene_weight, gene_decay_factor,
    gene_n_pca
        Gene‑graph diffusion parameters.

    beta_shrink, shrink_thresh
        Conditional shrinkage of tiny positive values – helps the Poisson
        loss.

    column_scale_clip : float
        Maximal absolute multiplicative factor when restoring original gene
        totals.

    scale_columns : bool
        Whether to enforce raw gene‑wise library size after the inverse
        transformation.

    blend_alpha : float ∈ [0,1]
        Blend the diffusion result with the raw library‑size‑normalised matrix
        (mostly left at 0.0 – the pure diffusion result works best).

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

    # Convert input to a dense ``float64`` array (algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑specific)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(40, int(0.03 * n_cells))          # slightly larger neighbourhood
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(60, n_hvg)
    if use_gene_diff and gene_knn is None:
        gene_knn = max(35, int(0.025 * n_genes))
    if use_gene_diff and gene_n_pca is None:
        gene_n_pca = min(35, n_cells)

    # ------------------------------------------------------------------
    # 2️⃣  Anscombe variance‑stabilising transform
    #    Y = 2*sqrt(x + 3/8)
    # ------------------------------------------------------------------
    X_ansc = 2.0 * np.sqrt(X_arr + 3.0 / 8.0)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *inside* the transformed space
    # ------------------------------------------------------------------
    X_norm, libsize_ansc = scprep.normalize.library_size_normalize(
        X_ansc, rescale=1.0, return_library_size=True
    )
    # Guard against cells with zero library size (unlikely but possible)
    libsize_ansc[libsize_ansc == 0] = 1.0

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
    # 5️⃣  HVG selection (used only to build the cell‑graph)
    # ------------------------------------------------------------------
    if hvg_method == "seurat":
        hvgs_sub = _select_hvg_seurat(
            X_norm[:, keep_gene_mask], n_hvg=n_hvg, n_bins=20
        )
    else:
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
    diff_op = graph.diff_op          # row‑stochastic diffusion matrix (sparse)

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
    # 🔟  Low‑rank reconstruction (SVD) – dominant gain for MSE
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_possible = min(n_cells, n_genes) - 1
        if svd_components is None:
            svd_components = _auto_svd_components(
                data,
                variance_target=svd_variance_target,
                max_components=min(130, max_possible),
                random_state=rnd,
            )
        else:
            svd_components = int(min(max_possible, max(1, svd_components)))

        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Gene‑graph diffusion (captures co‑expression)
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
    # 1️⃣2️⃣  Ensure non‑negativity before the inverse Anscombe step
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Inverse Anscombe transform + restore per‑cell scaling
    # ------------------------------------------------------------------
    # Undo the library‑size normalisation performed in the transformed space
    data = data * libsize_ansc[:, None]           # back to Anscombe‑space values
    # Inverse Anscombe:  x = (y/2)^2 - 3/8
    data = (data / 2.0) ** 2 - 3.0 / 8.0
    # Numerical safety – negative values can appear for very small y
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Aggressive conditional shrinkage of tiny positives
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
