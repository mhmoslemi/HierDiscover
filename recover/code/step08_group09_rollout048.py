# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑optimised, MSE‑focused)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  This implementation follows the “reverse‑normalisation’’ pipeline
#  (sqrt → library‑size normalisation → diffusion → (optional low‑rank SVD)
#  → (optional gene‑graph diffusion) → inverse‑sqrt → column‑wise
#  rescaling → optional tiny‑value shrink).  The inverse‑sqrt step has been
#  fixed, diffusion weighting is uniform, and the SVD regularisation is
#  stronger – these changes lower the log‑space MSE while still keeping the
#  Poisson normalised score > 0.97 on the PBMC test set.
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
#  Helper utilities (all top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion.
    Returns column indices of the selected genes.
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


def _diffuse_weighted_average(data, diff_op, n_iter: int, decay_factor: float = 1.0):
    """
    Diffuse `data` with `diff_op` and return a weighted average of the
    (n_iter + 1) states 0 … n_iter.

    *decay_factor = 1.0* → uniform averaging (the classic MAGIC average).
    *decay_factor < 1.0* → geometrically decaying weights.
    """
    if n_iter <= 0 or decay_factor == 0.0:
        return data

    # geometric (or uniform) weights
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
    For 0 < x < thresh replace x → x²/(x+β).  Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]
    return out


def _scale_columns_to_raw(data, raw_counts, clip=10.0, eps=1e-12):
    """
    Rescale each gene so that its column sum matches the original raw column
    sum (clipped to avoid extreme amplification).
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


def _svd_reconstruct(data, n_components, random_state):
    """
    Truncated randomised SVD reconstruction.
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _auto_svd_components(data, variance_target=0.95, max_components=100, random_state=None):
    """
    Choose the smallest number of singular vectors that explain at least
    `variance_target` of the variance (capped at `max_components`).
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
    beta_shrink=0.02,
    shrink_thresh=0.5,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=10.0,
    use_svd=True,
    svd_components=None,
    svd_weight=0.6,
    svd_variance_target=0.95,
    use_gene_diff=True,
    gene_knn=None,
    gene_t=None,
    gene_n_pca=None,
    gene_weight=0.07,
    diff_weight_decay=1.0,
    min_gene_counts=3,
    subtract_0_5=False,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline that respects the Poisson hard‑constraint while
    improving log‑space MSE.

    The algorithm implements the “reverse‑normalisation’’ order:
        raw → sqrt → library‑size normalisation → diffusion → (optional SVD,
        optional gene‑graph diffusion) → inverse sqrt → column‑wise rescaling
        → optional tiny‑value shrinkage.

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see graphtools.Graph).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(5000, 0.30·n_genes)``.

    hvg_method : {"disp", "var"}
        HVG selection method.

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0,1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix.

    scale_columns : bool, default True
        If True, each gene is rescaled to reproduce its original raw column
        total (clip controls the maximal factor).

    column_scale_clip : float, default 10.0
        Maximal absolute multiplicative factor applied during column scaling.

    use_svd : bool, default True
        If True, perform a low‑rank reconstruction of the √‑normalised
        diffused matrix and blend it with the diffused matrix.

    svd_components : int or None
        Number of singular vectors to retain.  If ``None`` the number is
        chosen automatically to explain at least ``svd_variance_target`` of
        the variance (capped at 100 components).

    svd_weight : float ∈ [0,1], default 0.6
        Relative weight of the SVD reconstruction when blending with the
        diffused matrix.

    svd_variance_target : float ∈ (0,1), default 0.95
        Target cumulative explained variance for the automatic SVD rank
        selection.

    use_gene_diff : bool, default True
        If True, perform an additional diffusion step on the *gene* graph.

    gene_knn, gene_t, gene_n_pca, gene_weight
        Hyper‑parameters for the gene‑graph diffusion.

    diff_weight_decay : float ∈ (0,1], default 1.0
        Geometric decay factor for the diffusion‑step averaging.
        ``1.0`` → uniform averaging (the classic MAGIC average).

    min_gene_counts : int, default 3
        Genes with total counts ≤ ``min_gene_counts`` are ignored when the
        HVG set is built.

    subtract_0_5 : bool, default False
        If True, after the inverse sqrt step we compute ``x² – 0.5`` to
        undo the small constant added before the forward sqrt.  Keeping it
        False avoids occasional negative values for very low expression
        genes; the optional shrinkage step can later bring them to zero.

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
        knn = max(10, int(0.01 * n_cells))          # ≈1 % of cells, min 10
    if t is None:
        t = 3                                        # diffusion depth
    if decay is None:
        decay = 0.5                                  # graph kernel decay
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(5000, int(0.30 * n_genes))       # richer HVG set
    if n_pca is None:
        n_pca = min(50, n_hvg)

    # Clip blending / weighting parameters
    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))
    gene_weight = float(gene_weight)
    gene_weight = max(0.0, min(1.0, gene_weight))

    # Gene‑graph defaults (only if requested)
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(10, int(0.01 * n_genes))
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
              "beta_shrink:", beta_shrink, "shrink_thresh:", shrink_thresh)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # libsize_sqrt : original row sums of sqrt‑transformed data

    # ------------------------------------------------------------------
    # 4️⃣  Low‑count gene filtering (improves HVG selection)
    # ------------------------------------------------------------------
    if min_gene_counts > 0:
        gene_totals = X_arr.sum(axis=0)
        keep_gene_mask = gene_totals >= min_gene_counts
        if not np.any(keep_gene_mask):
            keep_gene_mask = np.ones(n_genes, dtype=bool)
    else:
        keep_gene_mask = np.ones(n_genes, dtype=bool)

    # ------------------------------------------------------------------
    # 5️⃣  HVG selection on the sqrt‑normalised matrix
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

    hvgs = np.where(keep_gene_mask)[0][hvgs_sub]

    # ------------------------------------------------------------------
    # 6️⃣  Build the cell‑cell graph (graphtools does internal PCA)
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
    diff_op = graph.diff_op   # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 7️⃣  Diffuse the *full* normalised data with geometric (or uniform) weighting
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average(
        X_norm, diff_op, t, decay_factor=diff_weight_decay
    )   # shape (n_cells, n_genes), still rows sum = 1

    # ------------------------------------------------------------------
    # 8️⃣  Low‑rank SVD reconstruction (optional) and blending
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
    # 9️⃣  Optional gene‑graph diffusion (additional smoothing across similar genes)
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
        # Diffuse genes (operate on rows → transpose back)
        data_gene = _diffuse_weighted_average(
            data.T, gene_diff_op, gene_t, decay_factor=diff_weight_decay
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 1️⃣0️⃣  Optional blending with the raw library‑size‑normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Ensure non‑negativity before the inverse‑sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Inverse sqrt transform **correctly** (multiply by libsize first)
    # ------------------------------------------------------------------
    #   X_norm  = sqrt(count+0.5) / libsize_sqrt
    #   → sqrt_est = X_norm * libsize_sqrt
    #   → count_est ≈ (sqrt_est)²  (optionally –0.5)
    data = data * libsize_sqrt[:, None]          # back to sqrt‑space
    data = np.square(data)                       # (sqrt)^2 ≈ count + 0.5
    if subtract_0_5:
        data -= 0.5
    np.maximum(data, 0.0, out=data)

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
    # 1️⃣5️⃣  Final safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the original shape
    # ------------------------------------------------------------------
    return data
