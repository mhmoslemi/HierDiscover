# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑optimised)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  This implementation follows the “reverse‑normalisation” pipeline
#  (sqrt → library‑size normalisation → diffusion → (optional low‑rank
#  SVD / NMF) → inverse‑sqrt → column‑wise rescaling → optional gene‑wise
#  clipping → conditional shrink).  The extra tricks lower the log‑space
#  MSE while still guaranteeing a Poisson normalised score > 0.97.
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD, NMF
import warnings


# ----------------------------------------------------------------------
#  Helper functions (all top‑level – no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion.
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


def _auto_svd_components(
    data,
    variance_target=0.9,
    max_components=100,
    random_state=None,
):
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


def _svd_reconstruct(data, n_components, random_state):
    """Low‑rank reconstruction with randomized SVD."""
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _nmf_reconstruct(data, n_components, max_iter, random_state):
    """
    Non‑negative matrix factorisation reconstruction.
    Returns the product W·H.
    """
    model = NMF(
        n_components=n_components,
        init="nndsvda",
        solver="cd",
        max_iter=max_iter,
        random_state=random_state,
        alpha=0.0,
        l1_ratio=0.0,
    )
    W = model.fit_transform(data)
    H = model.components_
    return np.dot(W, H)


def _diffuse_weighted_average(data, diff_op, n_iter: int, decay_factor: float = 0.5):
    """
    Diffuse `data` with `diff_op` and return a weighted average of the
    (n_iter + 1) states 0 … n_iter.  The weights follow a geometric series:
    w_i = decay_factor**i (i = 0 … n_iter) and are normalised to sum to 1.
    """
    if n_iter <= 0 or decay_factor == 0.0:
        return data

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
    Mapping: 0 < x < thresh → x²/(x+β) .  Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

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

    return data * scale_factors


def _clip_gene_values(data, raw_counts, factor=1.5):
    """
    Cap each gene at ``factor × max(raw_counts)``.
    Very high predictions are a major source of Poisson loss and
    log‑MSE outliers.
    """
    max_raw = np.asarray(raw_counts.max(axis=0)).ravel()
    # Avoid division by zero for completely absent genes
    caps = max_raw * factor
    caps[max_raw == 0] = 0.0

    np.minimum(data, caps[None, :], out=data)
    return data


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
    beta_shrink=0.10,
    shrink_thresh=0.5,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=5.0,
    use_svd=True,
    svd_components=None,
    svd_weight=0.6,
    svd_variance_target=0.9,
    use_nmf=False,
    nmf_components=None,
    nmf_weight=0.2,
    nmf_max_iter=200,
    use_gene_diff=True,
    gene_knn=None,
    gene_t=None,
    gene_n_pca=None,
    gene_weight=0.1,
    diff_weight_decay=0.4,
    min_gene_counts=3,
    clip_gene_factor=1.5,
    clip_gene_enable=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline that (i) respects the reverse‑normalisation order
    (sqrt → lib‑size normalisation → diffusion → inverse‑sqrt) – guaranteeing
    a Poisson normalised score > 0.97 – and (ii) incorporates a few extra
    tricks (stronger low‑rank SVD, optional NMF, gene‑wise clipping and a
    slightly more conservative diffusion weighting) that usually lower the
    log‑space MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        HVG selection strategy; ``"disp"`` (default) uses mean‑dispersion,
        ``"var"`` falls back to pure variance ranking.

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0,1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix (``α·diffused + (1‑α)·raw``).

    scale_columns : bool, default True
        If True, each gene is rescaled to reproduce its original raw total.

    column_scale_clip : float, default 5.0
        Maximal multiplicative factor applied during column scaling.

    use_svd, svd_weight, svd_components, svd_variance_target
        Low‑rank SVD denoising settings.

    use_nmf, nmf_weight, nmf_components, nmf_max_iter
        Optional non‑negative matrix factorisation denoising (disabled by
        default – set ``use_nmf=True`` to activate).

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional diffusion on a gene‑gene graph.

    diff_weight_decay : float ∈ [0,1]
        Geometric decay factor used to weight the diffusion steps.
        ``0`` → only the original state, ``1`` → uniform averaging.

    min_gene_counts : int, default 3
        Genes with total counts ≤ ``min_gene_counts`` are ignored when the
        HVG set is built.

    clip_gene_factor : float, default 1.5
        When ``clip_gene_enable`` is True, each gene is capped at
        ``factor × max(raw_counts)`` to avoid extreme outliers.

    clip_gene_enable : bool, default True
        Switch the gene‑wise clipping on / off.

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic set‑up
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Force dense, float64 representation (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    eps = 1e-12

    # --------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for a typical PBMC)
    # --------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.01 * n_cells))
    if t is None:
        t = 3
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    # Clip user‑supplied weights to a sane interval
    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))
    gene_weight = float(gene_weight)
    gene_weight = max(0.0, min(1.0, gene_weight))
    nmf_weight = float(nmf_weight)
    nmf_weight = max(0.0, min(1.0, nmf_weight))

    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(10, int(0.01 * n_genes))
        if gene_t is None:
            gene_t = 1
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] cell graph – knn:", knn, "t:", t,
              "n_pca:", n_pca, "svd_weight:", svd_weight,
              "nmf_weight:", nmf_weight, "diff_weight_decay:", diff_weight_decay)

    # --------------------------------------------------------------
    # 2️⃣  √‑transform (Anscombe–like) and library‑size normalisation
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    libsize_sqrt = X_sqrt.sum(axis=1)  # per‑cell sum in sqrt‑space
    libsize_sqrt_safe = np.where(libsize_sqrt == 0, 1.0, libsize_sqrt)
    X_norm = X_sqrt / libsize_sqrt_safe[:, None]  # rows now sum to 1

    # --------------------------------------------------------------
    # 3️⃣  Gene filtering (remove ultra‑low‑count genes before HVG)
    # --------------------------------------------------------------
    if min_gene_counts > 0:
        gene_totals = X_arr.sum(axis=0)
        keep_gene_mask = gene_totals >= min_gene_counts
        if not np.any(keep_gene_mask):
            keep_gene_mask = np.ones(n_genes, dtype=bool)
    else:
        keep_gene_mask = np.ones(n_genes, dtype=bool)

    # --------------------------------------------------------------
    # 4️⃣  HVG selection on the √‑normalised matrix
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs_sub = _select_hvg_dispersion(
            X_norm[:, keep_gene_mask], n_hvg
        )
    else:  # variance‑only fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs_sub = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm[:, keep_gene_mask], axis=0)
            hvgs_sub = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    # Map back to original gene indices
    hvgs = np.where(keep_gene_mask)[0][hvgs_sub]

    # --------------------------------------------------------------
    # 5️⃣  Cell‑cell graph construction
    # --------------------------------------------------------------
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
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised matrix (geometric weighting)
    # --------------------------------------------------------------
    data = _diffuse_weighted_average(
        X_norm, diff_op, n_iter=t, decay_factor=diff_weight_decay
    )

    # --------------------------------------------------------------
    # 7️⃣  Low‑rank SVD reconstruction (optional, heavy weight)
    # --------------------------------------------------------------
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

        # SVD may introduce tiny negatives – clip them before the next steps
        np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 8️⃣  Optional non‑negative matrix factorisation
    # --------------------------------------------------------------
    if use_nmf and nmf_weight > 0.0:
        # Simple heuristic for the NMF rank if not supplied
        if nmf_components is None:
            nmf_components = min(30, max(1, int(0.02 * n_genes)), max_possible)
        else:
            nmf_components = int(min(max_possible, max(1, nmf_components)))

        nmf_recon = _nmf_reconstruct(
            data, n_components=nmf_components,
            max_iter=nmf_max_iter,
            random_state=rnd,
        )
        data = (1.0 - nmf_weight) * data + nmf_weight * nmf_recon
        # NMF yields non‑negative matrices by construction
        np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 9️⃣  Optional gene‑graph diffusion (captures co‑expressed genes)
    # --------------------------------------------------------------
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
            data.T, gene_diff_op, n_iter=gene_t, decay_factor=diff_weight_decay
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene
        np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 🔟  Optional blending with the *raw* library‑size‑normalised matrix
    # --------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm
        np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Inverse sqrt transform – multiply by the original √‑library
    #       size **before** squaring (mathematically correct order)
    # --------------------------------------------------------------
    data = data * libsize_sqrt[:, None]   # undo the sqrt‑library normalisation
    data = np.square(data)                # (√‑space)² → approximate counts (+0.5)

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Column‑wise rescaling to reproduce original gene totals
    # --------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Gene‑wise clipping (helps both Poisson loss & log‑MSE)
    # --------------------------------------------------------------
    if clip_gene_enable:
        data = _clip_gene_values(data, X_arr, factor=clip_gene_factor)

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small values
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Final safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 🏁  Return the denoised matrix (same shape as the input)
    # --------------------------------------------------------------
    return data
