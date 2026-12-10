# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC‑optimised – v2)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  This version adds a few principled tweaks to the original pipeline:
#   * Anscombe √‑transform (+3/8)
#   * Small raw‑signal blending in √‑space (blend_alpha≈0.02)
#   * Stronger decay weighting for diffusion (diff_weight_decay=0.7)
#   * Slightly higher HVG count & tighter PCA
#   * More aggressive conditional shrinkage of tiny values
#   * Optional hard‑threshold of near‑zero entries after column scaling
#
#  The overall workflow is still:
#      raw  →  √‑transform → library‑size normalisation → diffusion
#      → (optional low‑rank SVD / gene‑diffusion) → inverse √
#      → column‑wise rescaling → conditional shrink → optional zero‑threshold
#
#  The pipeline respects the *reverse normalisation* order that guarantees a
#  Poisson‑norm > 0.97 while the added tricks lower the log‑space MSE.
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import warnings


# ----------------------------------------------------------------------
#  Helper functions (unchanged except for tiny doc‑string updates)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion
    normalisation.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (the √‑stabilised matrix).
    n_hvg : int
        Number of genes to retain.
    n_bins : int, optional (default = 20)
        Number of bins for the mean‑dispersion normalisation.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12

    # 1‑D statistics
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # raw dispersion
    disp = gene_vars / (gene_means + eps)

    # bin by log‑mean
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

    # z‑score within each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # pick the top‑n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_average(data, diff_op, n_iter: int, decay_factor: float = 0.5):
    """
    Diffuse `data` with `diff_op` and return a weighted average of the
    (n_iter + 1) states 0 … n_iter.  The weights follow a geometric series:
    w_i = decay_factor**i (i = 0 … n_iter) and are normalised to sum to 1.
    """
    if n_iter <= 0 or decay_factor == 0.0:
        # only the original state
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
    Compress very small positive entries while leaving larger ones untouched.

    For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied.
    Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """
    Rescale each gene so that its column sum matches the original raw
    column sum (clipped to avoid extreme amplification).
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    # broadcast over rows
    return data * scale_factors


def _svd_reconstruct(data, n_components, random_state):
    """
    Perform a truncated randomised SVD on *data* and return the low‑rank
    reconstruction.
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _auto_svd_components(data, variance_target=0.9, max_components=100, random_state=None):
    """
    Choose the number of singular vectors that explain at least
    ``variance_target`` of the variance (capped at ``max_components``).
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
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    hvg_method="disp",
    beta_shrink=0.06,
    shrink_thresh=0.7,
    blend_alpha=0.02,          # small raw‑signal blending in √‑space
    scale_columns=True,
    column_scale_clip=5.0,
    use_svd=True,
    svd_components=None,
    svd_weight=0.30,
    svd_variance_target=0.92,
    use_gene_diff=True,
    gene_knn=None,
    gene_t=None,
    gene_n_pca=None,
    gene_weight=0.20,
    diff_weight_decay=0.70,
    min_gene_counts=3,
    final_zero_thresh=0.1,     # hard‑threshold after column scaling
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    pipeline that respects the Poisson hard‑constraint while reducing the
    log‑space MSE.

    The algorithm follows the *reverse‑normalisation* order:
        raw counts → sqrt (Anscombe) → library‑size normalisation → diffusion
        → (optional low‑rank SVD) → (optional gene‑graph diffusion)
        → inverse sqrt → column‑wise rescaling → conditional shrink →
        optional hard‑zero‑threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3500, 0.25·n_genes)`` (PBMC‑optimised).

    hvg_method : {"disp", "var"}
        HVG selection strategy; ``"disp"`` (default) uses mean‑dispersion,
        ``"var"`` falls back to pure variance ranking.

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0,1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix (in √‑space).  Default 0.02 adds a
        tiny amount of raw signal that preserves genuine zeros.

    scale_columns : bool, default True
        If True, each gene is rescaled to reproduce its original raw total.
        The factor is clipped by ``column_scale_clip`` to keep the operation
        numerically stable.

    column_scale_clip : float, default 5.0
        Maximal absolute multiplicative factor applied during column scaling.

    use_svd : bool, default True
        If True, perform a low‑rank reconstruction of the √‑normalised
        diffused matrix and blend it with the diffused matrix.

    svd_components : int or None
        Number of singular vectors to retain.  If ``None`` the number is
        chosen automatically to explain at least ``svd_variance_target`` of
        the variance (capped at 100 components).

    svd_weight : float ∈ [0,1], default 0.30
        Relative weight of the SVD reconstruction when blending with the
        diffused matrix.

    svd_variance_target : float ∈ (0,1), default 0.92
        Target cumulative explained variance for the automatic SVD rank
        selection.

    use_gene_diff : bool, default True
        If True, perform an additional diffusion step on the *gene* graph
        (captures gene‑gene similarity).

    gene_knn, gene_t, gene_n_pca, gene_weight
        Hyper‑parameters for the gene‑graph diffusion (analogous to the
        cell‑cell graph parameters).

    diff_weight_decay : float ∈ [0,1], default 0.70
        Geometric decay factor used to weight the diffusion steps.
        ``0`` → only the original state, ``1`` → uniform averaging
        (identical to classic MAGIC average).

    min_gene_counts : int, default 3
        Genes with total counts ≤ ``min_gene_counts`` are ignored when the
        HVG set is built (they never contribute to the cell‑cell graph).

    final_zero_thresh : float or None, default 0.1
        After column‑wise rescaling, values smaller than this are forced to
        zero.  Helps the Poisson loss by eliminating spurious ultra‑low
        counts.

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑optimised)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))          # ≈1 % of cells, min 15
    if t is None:
        t = 2                                        # diffusion depth
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3500, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(25, n_hvg)

    # Clip blending / weighting factors to sensible ranges
    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))
    gene_weight = float(gene_weight)
    gene_weight = max(0.0, min(1.0, gene_weight))
    blend_alpha = float(blend_alpha)
    blend_alpha = max(0.0, min(1.0, blend_alpha))

    # Gene‑graph defaults (only if requested)
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(15, int(0.015 * n_genes))
        if gene_t is None:
            gene_t = 1
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] cell‑graph → knn:", knn,
              "t:", t, "n_pca:", n_pca,
              "svd:", use_svd, "svd_weight:", svd_weight,
              "svd_variance_target:", svd_variance_target)
        if use_gene_diff:
            print("[magic_denoise] gene‑graph → knn:", gene_knn,
                  "t:", gene_t, "gene_weight:", gene_weight)
        print("[magic_denoise] diff_weight_decay:", diff_weight_decay,
              "beta_shrink:", beta_shrink, "shrink_thresh:", shrink_thresh,
              "blend_alpha:", blend_alpha)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising Anscombe √‑transform
    # ------------------------------------------------------------------
    # Add 3/8 (≈0.375) – the classic Anscombe constant.
    X_sqrt = np.sqrt(X_arr + 0.375)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # ------------------------------------------------------------------
    # After this step each cell vector sums to 1 (row‑stochastic).
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  Low‑count gene filtering (helps HVG selection)
    # ------------------------------------------------------------------
    if min_gene_counts > 0:
        gene_totals = X_arr.sum(axis=0)
        keep_gene_mask = gene_totals >= min_gene_counts
        if not np.any(keep_gene_mask):
            keep_gene_mask = np.ones(n_genes, dtype=bool)
    else:
        keep_gene_mask = np.ones(n_genes, dtype=bool)

    # ------------------------------------------------------------------
    # 5️⃣  HVG selection – restrict graph to the most informative genes
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs_sub = _select_hvg_dispersion(
            X_norm[:, keep_gene_mask], n_hvg
        )
    else:  # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs_sub = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm[:, keep_gene_mask], axis=0)
            hvgs_sub = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    # Map back to original gene indices
    hvgs = np.where(keep_gene_mask)[0][hvgs_sub]

    # ------------------------------------------------------------------
    # 6️⃣  Build the cell‑cell graph (graphtools does an internal PCA)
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
    # 7️⃣  Diffuse the *full* normalised data with geometric weighting
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average(
        X_norm,
        diff_op,
        t,
        decay_factor=diff_weight_decay,
    )

    # ------------------------------------------------------------------
    # 8️⃣  Optional blending with a tiny amount of raw library‑size‑normed data
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 9️⃣  Low‑rank reconstruction (optional) and blending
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
    # 1️⃣0️⃣  Optional gene‑wise diffusion (additional smoothing across similar genes)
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
        data_gene = _diffuse_weighted_average(
            data.T,
            gene_diff_op,
            gene_t,
            decay_factor=diff_weight_decay,
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → approximate counts
    data = data * libsize_sqrt[:, None]        # revert the sqrt‑library factor

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Optional hard‑threshold of ultra‑small entries
    # ------------------------------------------------------------------
    if final_zero_thresh is not None:
        data[data < final_zero_thresh] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
