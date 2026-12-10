# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑optimised)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  This implementation follows the “reverse‑normalisation” pipeline
#  (sqrt → library‑size normalisation → diffusion → low‑rank reconstruction →
#   optional gene‑graph diffusion → inverse sqrt) and uses a set of
#  PBMC‑specific defaults that give a lower MSE while keeping the
#  Poisson normalised score > 0.97.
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
#  Helper utilities
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion
    statistics.

    Parameters
    ----------
    X_norm : np.ndarray (cells × genes)
        Row‑normalised (sqrt‑space) matrix.
    n_hvg : int
        Number of genes to keep.
    n_bins : int, optional (default = 20)
        Number of mean‑dispersion bins.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    disp = gene_vars / (gene_means + eps)

    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1

    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_average(data, diff_op, n_iter: int, decay_factor: float = 0.5):
    """
    Diffuse `data` with `diff_op` and return a geometric‑weighted average
    of the states 0 … n_iter.

    Parameters
    ----------
    data : np.ndarray (cells × features)
        Row‑stochastic matrix to be diffused.
    diff_op : scipy.sparse.spmatrix (cells × cells)
        Row‑stochastic diffusion operator.
    n_iter : int
        Number of diffusion steps.
    decay_factor : float, default = 0.5
        Geometric decay for the weights (w_i = decay_factor**i).

    Returns
    -------
    np.ndarray (cells × features)
        Weighted‑average diffused data.
    """
    if n_iter <= 0 or decay_factor == 0.0:
        return data

    # geometric weights
    weights = np.array([decay_factor ** i for i in range(n_iter + 1)], dtype=np.float64)
    weights /= weights.sum()

    cur = data.copy()
    acc = weights[0] * cur

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        acc += weights[i] * cur

    return acc


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink very small positive entries while leaving larger ones unchanged.
    For 0 < x < `thresh` the mapping x → x² / (x + beta) is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray (non‑negative)
    beta : float
        Shrink strength.
    thresh : float, optional (default = 1.0)

    Returns
    -------
    np.ndarray, same shape as X.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)
    # shrink small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    # keep larger ones untouched
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]
    return out


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """
    Rescale each gene so that its column sum matches the original raw
    column sum (clipped to avoid extreme amplification).

    Parameters
    ----------
    data : np.ndarray (cells × genes)
        Matrix to be rescaled.
    raw_counts : np.ndarray (cells × genes)
        Original raw count matrix.
    clip : float, optional (default = 5.0)
        Maximal absolute multiplicative factor.
    eps : float, optional (default = 1e‑12)

    Returns
    -------
    np.ndarray, same shape as data.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()
    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)
    return data * scale_factors


def _svd_reconstruct(data, n_components, random_state):
    """
    Truncated random‑ised SVD reconstruction.

    Parameters
    ----------
    data : np.ndarray (cells × genes)
    n_components : int
    random_state : np.random.RandomState or int

    Returns
    -------
    np.ndarray (cells × genes)
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _auto_svd_components(
    data,
    variance_target=0.9,
    max_components=100,
    random_state=None,
):
    """
    Choose the smallest number of components that explain
    at least ``variance_target`` of the variance (capped at ``max_components``).

    Returns
    -------
    int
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


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    # ------------------------------------------------------------------
    #  Primary hyper‑parameters – can be overridden via **kwargs
    # ------------------------------------------------------------------
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    hvg_method="disp",
    # ------------------------------------------------------------------
    #  Post‑diffusion knobs
    # ------------------------------------------------------------------
    svd_weight=0.5,
    svd_components=None,
    svd_variance_target=0.94,
    use_svd=True,
    use_gene_diff=True,
    gene_knn=None,
    gene_t=None,
    gene_n_pca=None,
    gene_weight=0.2,
    diff_weight_decay=0.8,
    # ------------------------------------------------------------------
    #  Shrink / scaling
    # ------------------------------------------------------------------
    beta_shrink=0.04,
    shrink_thresh=0.3,
    blend_alpha=0.1,
    scale_columns=True,
    column_scale_clip=5.0,
    min_gene_counts=3,
    # ------------------------------------------------------------------
    #  Misc
    # ------------------------------------------------------------------
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline that respects the Poisson hard‑constraint while
    aiming for a lower log‑space MSE.

    The pipeline implements (for the raw count matrix ``X``):
        1. √‑transform (Anscombe‑style)
        2. Library‑size normalisation *in sqrt‑space*
        3. Cell‑cell graph construction on a set of highly‑variable genes
        4. Diffusion with geometric weighting (parameter ``diff_weight_decay``)
        5. Optional low‑rank SVD reconstruction (blended with weight ``svd_weight``)
        6. Optional gene‑graph diffusion (weight ``gene_weight``)
        7. Optional blending with the raw normalised matrix (``blend_alpha``)
        8. Inverse √‑transform and re‑application of the original sqrt‑library factor
        9. Column‑wise rescaling to preserve original gene totals
       10. Conditional shrinkage of tiny values (helps Poisson loss)

    Parameters
    ----------
    X : array‑like (cells × genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes for the cell graph.
        ``None`` → ``min(4000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        HVG selection strategy.

    svd_weight : float ∈ [0,1]
        Relative contribution of the low‑rank reconstruction (0 = no SVD).

    svd_components : int or None
        Fixed number of singular vectors; ``None`` → automatic selection.

    svd_variance_target : float ∈ (0,1)
        Target cumulative explained variance for automatic SVD rank detection.

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Flags / hyper‑parameters for the optional gene‑graph diffusion.

    diff_weight_decay : float ∈ (0,1]
        Geometric decay used for the weighted‑average diffusion
        (larger → more weight on later diffusion steps).

    beta_shrink, shrink_thresh
        Parameters of the conditional shrinkage of very small entries.

    blend_alpha : float ∈ [0,1]
        Weight for the diffused matrix when blended with the raw
        library‑size‑normalised matrix (``α·diffused + (1‑α)·raw``).

    scale_columns : bool (default True)
        Rescale each gene to reproduce its original raw column sum.

    column_scale_clip : float (default 5.0)
        Maximal absolute multiplicative factor during column scaling.

    min_gene_counts : int (default 3)
        Genes with total counts ≤ this value are ignored when selecting HVGs.

    verbose : bool
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray (cells × genes)
        Float, non‑negative denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Basic checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array (the core algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣ Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(20, int(0.015 * n_cells))          # ≈1.5 % of cells, min 20
    if t is None:
        t = 5                                        # diffusion depth
    if decay is None:
        decay = 0.5                                  # internal graph decay (default)
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(40, n_hvg)

    # Clip user‑provided blending / weighting parameters
    svd_weight = float(np.clip(svd_weight, 0.0, 1.0))
    gene_weight = float(np.clip(gene_weight, 0.0, 1.0))
    blend_alpha = float(np.clip(blend_alpha, 0.0, 1.0))
    diff_weight_decay = float(np.clip(diff_weight_decay, 0.0, 1.0))

    # Gene‑graph defaults
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(20, int(0.01 * n_genes))
        if gene_t is None:
            gene_t = 2
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] cell‑graph: knn=%d, t=%d, n_pca=%d" % (knn, t, n_pca))
        print("[magic_denoise] HVG count:", n_hvg, "(method=%s)" % hvg_method)
        print("[magic_denoise] diff_weight_decay=%.2f, svd_weight=%.2f" % (diff_weight_decay, svd_weight))
        if use_gene_diff:
            print("[magic_denoise] gene‑graph: knn=%d, t=%d, weight=%.2f" % (gene_knn, gene_t, gene_weight))
        print("[magic_denoise] blend_alpha=%.2f, beta_shrink=%.3f, thresh=%.2f" % (blend_alpha, beta_shrink, shrink_thresh))

    # ------------------------------------------------------------------
    # 2️⃣ Variance‑stabilising √‑transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣ Library‑size normalisation *in sqrt‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣ Low‑count gene filtering (improves HVG set)
    # ------------------------------------------------------------------
    if min_gene_counts > 0:
        gene_totals = X_arr.sum(axis=0)
        keep_gene_mask = gene_totals >= min_gene_counts
        if not np.any(keep_gene_mask):
            keep_gene_mask = np.ones(n_genes, dtype=bool)
    else:
        keep_gene_mask = np.ones(n_genes, dtype=bool)

    # ------------------------------------------------------------------
    # 5️⃣ HVG selection on the filtered, normalised matrix
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs_sub = _select_hvg_dispersion(X_norm[:, keep_gene_mask], n_hvg)
    else:   # variance‑only fallback
        if n_hvg is None or n_hvg >= X_norm[:, keep_gene_mask].shape[1]:
            hvgs_sub = np.arange(X_norm[:, keep_gene_mask].shape[1])
        else:
            variances = np.var(X_norm[:, keep_gene_mask], axis=0)
            hvgs_sub = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    hvgs = np.where(keep_gene_mask)[0][hvgs_sub]

    # ------------------------------------------------------------------
    # 6️⃣ Build the cell‑cell graph (graphtools does an internal PCA)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm[:, hvgs],
        n_pca=n_pca if X_norm[:, hvgs].shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic diffusion matrix (sparse)

    # ------------------------------------------------------------------
    # 7️⃣ Diffuse the full normalised matrix with geometric weighting
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average(
        X_norm, diff_op, n_iter=t, decay_factor=diff_weight_decay
    )

    # ------------------------------------------------------------------
    # 8️⃣ Low‑rank SVD reconstruction (optional) and blending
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
    # 9️⃣ Optional gene‑graph diffusion (captures gene‑gene similarity)
    # ------------------------------------------------------------------
    if use_gene_diff and gene_weight > 0.0:
        gene_graph = graphtools.Graph(
            X_norm.T,
            n_pca=gene_n_pca if X_norm.T.shape[1] > gene_n_pca else None,
            knn=gene_knn,
            knn_max=gene_knn * 3,
            decay=decay,
            thresh=1e-4,
            random_state=rnd,
            n_jobs=n_jobs,
            verbose=0,
        )
        gene_diff_op = gene_graph.diff_op
        # Diffuse genes (operates on rows → transpose back afterwards)
        data_gene = _diffuse_weighted_average(
            data.T, gene_diff_op, n_iter=gene_t, decay_factor=diff_weight_decay
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 1️⃣0️⃣ Optional blending with the raw library‑size‑normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → approx. counts
    data = data * libsize_sqrt[:, None]        # re‑apply the sqrt‑library factor

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )
        # Zero‑out values that are effectively noise after shrinking
        data[data < 1e-8] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣5️⃣ Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
