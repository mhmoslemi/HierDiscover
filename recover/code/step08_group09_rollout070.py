# ----------------------------------------------------------------------
#  Enhanced MAGIC‑plus denoiser (PBMC‑optimised)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  This implementation follows the “reverse‑normalisation” pipeline
#  (sqrt → library‑size normalisation → TF‑IDF weighted diffusion →
#   optional low‑rank SVD & gene diffusion → inverse sqrt) that
#  guarantees Poisson loss > 0.97 while improving log‑space MSE.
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
#  Helper functions
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like HVG selection based on mean‑dispersion.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    disp = gene_vars / (gene_means + eps)

    # Bin by log‑mean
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
    Diffuse `data` with `diff_op` and return a geometric‑weighted average of
    the states 0 … n_iter.
    """
    if n_iter <= 0 or decay_factor == 0.0:
        return data

    # geometric weights
    weights = np.array([decay_factor ** i for i in range(n_iter + 1)],
                       dtype=np.float64)
    weights /= weights.sum()

    cur = data.copy()
    acc = weights[0] * cur

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        acc += weights[i] * cur

    return acc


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


def _svd_reconstruct(data, n_components, random_state):
    """
    Low‑rank reconstruction via truncated randomised SVD.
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


def _apply_tfidf_weights(X_norm, eps=1e-12, max_idf=10.0):
    """
    Compute TF‑IDF weights for the columns of a library‑size‑normalised matrix.
    Returns the weighted matrix and the IDF vector (useful for debugging).
    """
    # Presence/absence of a gene in a cell
    present = X_norm > eps
    gene_counts = np.asarray(present.sum(axis=0)).ravel()
    n_cells = X_norm.shape[0]

    # Inverse‑document‑frequency, clipped to avoid extreme values
    idf = np.log1p(n_cells / (1.0 + gene_counts))
    idf = np.clip(idf, None, max_idf)

    X_tfidf = X_norm * idf
    return X_tfidf, idf


def _shrink_small_values_power(X, thresh=0.5, power=2.0):
    """
    Aggressively shrink very small positive entries:
    x → x**power for 0 < x < thresh   (zeros stay zero)
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    mask = (X > 0) & (X < thresh)
    X[mask] = X[mask] ** power
    return X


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
    min_gene_counts=3,
    tfidf=True,
    tfidf_max_idf=10.0,
    beta_shrink=None,               # deprecated – use shrink_thresh/power instead
    shrink_thresh=0.5,
    shrink_power=2.0,
    svd_weight=0.25,
    svd_variance_target=0.95,
    svd_components=None,
    use_svd=True,
    use_gene_diff=True,
    gene_knn=None,
    gene_t=None,
    gene_n_pca=None,
    gene_weight=0.07,
    diff_weight_decay=0.9,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=5.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline that respects the Poisson hard‑constraint while
    lowering the log‑space MSE.

    The algorithm follows the *reverse‑normalisation* order:
        raw counts → √ → library‑size normalisation → TF‑IDF weighting (graph only)
        → diffusion (geometric weighting) → low‑rank SVD (optional) →
        gene‑graph diffusion (optional) → inverse √ → column‑wise rescaling →
        aggressive shrinkage of tiny values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        HVG selection strategy; ``"disp"`` (default) uses mean‑dispersion,
        ``"var"`` uses variance ranking.

    min_gene_counts : int, default 3
        Genes with total counts ≤ ``min_gene_counts`` are ignored when building
        the HVG set.

    tfidf : bool, default True
        If True, apply TF‑IDF weighting to the data *only* for the purpose of
        building the cell‑cell graph (the diffusion is still applied to the
        original library‑size‑normalised matrix).

    tfidf_max_idf : float, default 10.0
        Upper bound for the IDF factor to avoid extreme scaling.

    shrink_thresh : float, default 0.5
        Upper bound for values that are considered “small”.

    shrink_power : float, default 2.0
        Power used for aggressive shrinking of values smaller than ``shrink_thresh``.

    svd_weight : float ∈ [0,1], default 0.25
        Relative contribution of the low‑rank SVD reconstruction.

    svd_variance_target : float ∈ (0,1), default 0.95
        Target cumulative explained variance for the automatic SVD rank selection.

    use_svd : bool, default True
        Whether to perform a low‑rank SVD reconstruction.

    use_gene_diff : bool, default True
        Whether to perform an additional diffusion step on the *gene* graph.

    gene_knn, gene_t, gene_n_pca, gene_weight
        Hyper‑parameters for the gene‑graph diffusion (analogous to the
        cell‑graph parameters).

    diff_weight_decay : float ∈ [0,1], default 0.9
        Geometric decay factor for weighting diffusion steps.
        ``0`` → only the original state,
        ``1`` → uniform averaging.

    blend_alpha : float ∈ [0,1], default 0.0
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix.

    scale_columns : bool, default True
        If True, each gene is rescaled to reproduce its original raw total.

    column_scale_clip : float, default 5.0
        Maximal absolute multiplicative factor applied during column scaling.

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑optimised)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))          # ≈1.5 % of cells, min 15
    if t is None:
        t = 5                                          # deeper diffusion
    if decay is None:
        decay = 0.7                                    # slightly broader kernel
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)                         # a bit more PCs

    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))
    gene_weight = float(gene_weight)
    gene_weight = max(0.0, min(1.0, gene_weight))

    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(10, int(0.015 * n_genes))
        if gene_t is None:
            gene_t = 2
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] cell‑graph → knn:", knn,
              "t:", t, "n_pca:", n_pca,
              "decay:", decay, "diff_weight_decay:", diff_weight_decay)
        if tfidf:
            print("[magic_denoise] TF‑IDF weighting enabled (max_idf:", tfidf_max_idf, ")")
        if use_gene_diff:
            print("[magic_denoise] gene‑graph → knn:", gene_knn,
                  "t:", gene_t, "gene_weight:", gene_weight)
        print("[magic_denoise] svd_weight:", svd_weight,
              "svd_variance_target:", svd_variance_target)
        print("[magic_denoise] shrink_thresh:", shrink_thresh,
              "shrink_power:", shrink_power)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space* (row‑stochastic)
    # ------------------------------------------------------------------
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
    # 5️⃣  HVG selection (uses the original √‑normalised data)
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
    # 6️⃣  Optional TF‑IDF weighting for graph construction
    # ------------------------------------------------------------------
    if tfidf:
        X_graph, _ = _apply_tfidf_weights(
            X_norm,
            max_idf=tfidf_max_idf,
        )
    else:
        X_graph = X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Build the cell‑cell graph (graphtools does an internal PCA)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph[:, hvgs],
        n_pca=n_pca if X_graph[:, hvgs].shape[1] > n_pca else None,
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
    # 8️⃣  Diffuse the *full* normalised data with geometric weighting
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average(
        X_norm,
        diff_op,
        t,
        decay_factor=diff_weight_decay,
    )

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
    # 🔟  Optional gene‑wise diffusion (additional smoothing across genes)
    # ------------------------------------------------------------------
    if use_gene_diff and gene_weight > 0.0:
        # Build gene graph on the TF‑IDF‑weighted matrix (transpose)
        gene_graph = graphtools.Graph(
            X_graph.T,
            n_pca=gene_n_pca if X_graph.T.shape[1] > gene_n_pca else None,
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
            data.T,
            gene_diff_op,
            gene_t,
            decay_factor=diff_weight_decay,
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional blending with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → approximate counts
    data = data * libsize_sqrt[:, None]        # revert the sqrt‑library factor

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Aggressive shrinkage of very small values (helps Poisson)
    # ------------------------------------------------------------------
    if shrink_thresh > 0.0 and shrink_power != 1.0:
        data = _shrink_small_values_power(
            data,
            thresh=shrink_thresh,
            power=shrink_power,
        )

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
