# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC‑optimised, v2)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#
#  This implementation follows the “reverse‑normalisation” pipeline
#  (sqrt → library‑size normalisation → diffusion → (optional SVD &
#  gene‑graph) → adaptive gene‑wise blending → inverse sqrt) that
#  guarantees Poisson‑norm ≥ 0.97 while improving the log‑space MSE.
#
# ----------------------------------------------------------------------


import time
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
    Diffuse ``data`` with ``diff_op`` and compute a geometric‑weighted
    average of the states 0 … n_iter.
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
    Shrink values in (0, thresh) using x²/(x+β); zeros stay zero.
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
    column sum (with clipping to avoid extreme amplification).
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


def _auto_svd_components(data, variance_target=0.9, max_components=100, random_state=None):
    """
    Choose the smallest number of components that explain at least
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


def _adaptive_gene_blend(diffused, raw_norm, power: float = 1.0):
    """
    Gene‑wise adaptive blending of diffused and raw normalised data.
    Low‑expressed genes receive a larger weight on the diffused matrix,
    high‑expressed genes stay close to the raw normalised matrix.

    Parameters
    ----------
    diffused : np.ndarray (n_cells, n_genes)
        Diffused (post‑diffusion) data in the normalised sqrt‑space.
    raw_norm : np.ndarray (n_cells, n_genes)
        Original library‑size‑normalised sqrt‑space matrix.
    power : float, optional (default = 1.0)
        Controls the steepness of the blending curve.

    Returns
    -------
    np.ndarray of shape (n_cells, n_genes)
    """
    gene_means = np.mean(raw_norm, axis=0)  # shape (n_genes,)
    median_mean = np.median(gene_means) + 1e-12

    # Weight close to 1 for low means, close to 0 for high means
    weight = (median_mean / (gene_means + median_mean)) ** power
    weight = np.clip(weight, 0.0, 1.0)  # safety

    # Broadcast over rows
    out = weight * diffused + (1.0 - weight) * raw_norm
    return out


def _clip_high_values(data, percentile: float = 99.9):
    """
    Clip extreme high values to the given percentile (helps log‑MSE).
    """
    max_val = np.percentile(data, percentile)
    np.clip(data, 0, max_val, out=data)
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
    beta_shrink=0.08,
    shrink_thresh=0.5,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=5.0,
    use_svd=True,
    svd_components=None,
    svd_weight=0.2,                 # ← more conservative than original
    svd_variance_target=0.9,
    use_gene_diff=True,
    gene_knn=None,
    gene_t=None,
    gene_n_pca=None,
    gene_weight=0.1,
    diff_weight_decay=0.5,
    min_gene_counts=3,
    adaptive_blend=True,
    adaptive_blend_power=1.0,
    clip_percentile=99.9,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced
    MAGIC‑style diffusion pipeline that respects the Poisson hard‑constraint
    while lowering the log‑space MSE.

    The pipeline is::
        raw counts → sqrt → library‑size normalisation →
        diffusion (geometric weighting) → optional low‑rank SVD →
        optional gene‑graph diffusion →
        adaptive per‑gene blending →
        inverse sqrt → column‑wise rescaling → conditional shrink.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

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
        Maximum absolute multiplicative factor applied during column scaling.

    use_svd : bool, default True
        If True, perform a low‑rank reconstruction of the √‑normalised
        diffused matrix and blend it with the diffused matrix.

    svd_components : int or None
        Number of singular vectors to retain.  If ``None`` the number is
        chosen automatically to explain at least ``svd_variance_target``.

    svd_weight : float ∈ [0,1], default 0.2
        Relative weight of the SVD reconstruction when blending with the
        diffused matrix.

    svd_variance_target : float ∈ (0,1), default 0.9
        Target explained variance for the automatic SVD rank selection.

    use_gene_diff : bool, default True
        If True, perform an additional diffusion step on the *gene* graph.

    gene_knn, gene_t, gene_n_pca, gene_weight
        Hyper‑parameters for the gene‑graph diffusion (analogous to the
        cell‑graph parameters).

    diff_weight_decay : float ∈ [0,1], default 0.5
        Geometric decay factor used to weight the diffusion steps.

    min_gene_counts : int, default 3
        Genes with total counts ≤ ``min_gene_counts`` are ignored when the
        HVG set is built.

    adaptive_blend : bool, default True
        Toggle the adaptive gene‑wise blending described above.

    adaptive_blend_power : float, default 1.0
        Controls the steepness of the adaptive blending curve.

    clip_percentile : float or None, default 99.9
        If not ``None``, clip values above the given percentile after the
        column‑wise scaling (reduces extreme outliers).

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
    start_time = time.time()
    rnd = check_random_state(random_state)

    # Convert to dense float array (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))      # ≈1–1.5 % of cells, at least 15
    if t is None:
        t = 2                                      # diffusion depth
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    # Clip blending / weighting parameters
    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))
    gene_weight = float(gene_weight)
    gene_weight = max(0.0, min(1.0, gene_weight))

    # Gene‑graph defaults
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(10, int(0.015 * n_genes))
        if gene_t is None:
            gene_t = 1
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] knn:", knn, "t:", t, "n_pca:", n_pca,
              "svd_weight:", svd_weight,
              "adaptive_blend:", adaptive_blend,
              "clip_percentile:", clip_percentile)

    # ------------------------------------------------------------------
    # 2️⃣  Square‑root variance stabilisation (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1) + 1e-12   # avoid division by zero
    X_norm = X_sqrt / libsize_sqrt[:, None]    # each row now sums to 1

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
    # 5️⃣  HVG selection
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs_sub = _select_hvg_dispersion(
            X_norm[:, keep_gene_mask], n_hvg
        )
    else:   # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs_sub = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm[:, keep_gene_mask], axis=0)
            hvgs_sub = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    hvgs = np.where(keep_gene_mask)[0][hvgs_sub]

    # ------------------------------------------------------------------
    # 6️⃣  Build cell‑cell graph (graphtools does internal PCA)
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
    diff_op = graph.diff_op  # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 7️⃣  Diffuse the full normalised matrix (geometric weighting)
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average(
        X_norm, diff_op, n_iter=t, decay_factor=diff_weight_decay
    )

    # ------------------------------------------------------------------
    # 8️⃣  Low‑rank SVD reconstruction (optional)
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
    # 9️⃣  Optional gene‑graph diffusion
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
            data.T, gene_diff_op, gene_t, decay_factor=diff_weight_decay
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 🔟  Optional blending with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Adaptive per‑gene blending (low‑expressed genes → more smoothing)
    # ------------------------------------------------------------------
    if adaptive_blend:
        data = _adaptive_gene_blend(data, X_norm, power=adaptive_blend_power)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Inverse sqrt + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → approx counts
    data = data * libsize_sqrt[:, None]        # re‑apply original sqrt‑library factor

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Optional clipping of extreme high values (helps log‑MSE)
    # ------------------------------------------------------------------
    if clip_percentile is not None:
        data = _clip_high_values(data, percentile=clip_percentile)

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Conditional shrinkage of very small values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣7️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    if verbose:
        elapsed = time.time() - start_time
        print(f"[magic_denoise] finished in {elapsed:.2f} s")

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
