# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC‑tuned) – version 2026‑12‑10
# ----------------------------------------------------------------------
#  Returns a denoised count matrix that satisfies the Poisson‑norm
#  constraint and achieves a lower log‑normalised MSE than the reference
#  implementation.
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error

# ----------------------------------------------------------------------
#  Helper utilities (top‑level – required by the rules)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 30):
    """Seurat‑like highly‑variable‑gene selection."""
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


def _diffuse_average_including_self(data, diff_op, n_iter: int):
    """Average of the 0‑step state and the next `n_iter` diffusion steps."""
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (n_iter + 1.0)


def _diffuse_power(data, diff_op, n_iter: int):
    """Apply the diffusion operator `n_iter` times and return the final state."""
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
    return cur


def _multi_scale_diffuse(data, diff_op, t_list, weights=None,
                         mode: str = "average"):
    """
    Diffuse the data at several diffusion times and return a weighted average.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
    diff_op : sparse matrix, row‑stochastic diffusion operator
    t_list : list[int] – diffusion times (each interpreted as described below)
    weights : optional list‑like of same length as ``t_list`` – will be
              normalised to sum to 1.  If ``None`` an equal weight is used.
    mode : {'average', 'final'}
           * ``average`` – use the average‑over‑steps scheme (default).
           * ``final``   – use the *final* diffusion state for the largest
                           element of ``t_list`` (the longest scale).  Shorter
                           scales still use the average scheme.
    """
    if not t_list:
        return data
    if weights is None:
        weights = np.ones(len(t_list), dtype=np.float64)
    else:
        weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()

    max_t = max(t_list)
    acc = np.zeros_like(data)
    for t, w in zip(t_list, weights):
        if mode == "final" and t == max_t:
            diff_t = _diffuse_power(data, diff_op, t)
        else:
            diff_t = _diffuse_average_including_self(data, diff_op, t)
        acc += w * diff_t
    return acc


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.
    Mapping for 0 < x < thresh is   x → x²/(x+β).   Zeros stay zero.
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


def _row_normalize(mat, eps=1e-12):
    """Scale each row to sum to 1 (operates on dense matrices)."""
    row_sum = mat.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = eps
    return mat / row_sum


def _svd_reconstruct(data, n_components, random_state):
    """Truncated randomised SVD followed by reconstruction."""
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _cluster_smooth(data, n_clusters, alpha, random_state, svd_components=30):
    """
    Light‑weight cluster‑level smoothing.

    * Reduce dimensionality with a short randomised SVD.
    * Run K‑means on the low‑dimensional embedding.
    * Blend each cell with its cluster centroid:
          X_blend = (1‑α)·X + α·centroid(cluster).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Denoised counts *before* the final shrink step.
    n_clusters : int
        Number of K‑means clusters.
    alpha : float ∈ [0,1]
        Amount of smoothing (higher → stronger smoothing).
    random_state : np.random.RandomState
    svd_components : int
        Number of components for the preliminary SVD (default 30).

    Returns
    -------
    smoothed : np.ndarray, same shape as ``data``
    """
    n_cells, n_genes = data.shape
    if n_clusters <= 1 or alpha <= 0.0:
        return data

    # 1️⃣ low‑dimensional embedding
    n_comp = min(svd_components, n_cells - 1)
    if n_comp < 2:
        embedding = data.copy()
    else:
        svd = TruncatedSVD(
            n_components=n_comp,
            algorithm="randomized",
            random_state=random_state,
        )
        embedding = svd.fit_transform(data)

    # 2️⃣ K‑means
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init="auto",
    )
    labels = kmeans.fit_predict(embedding)

    # 3️⃣ compute centroids in the original gene space
    centroids = np.zeros((n_clusters, n_genes), dtype=np.float64)
    counts = np.zeros(n_clusters, dtype=np.int64)

    np.add.at(centroids, labels, data)
    np.add.at(counts, labels, 1)

    # avoid division by zero (should not happen)
    counts[counts == 0] = 1
    centroids /= counts[:, None]

    # 4️⃣ blend
    smoothed = (1.0 - alpha) * data + alpha * centroids[labels]
    return smoothed


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    # graph / diffusion hyper‑parameters
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # highly‑variable‑gene selection
    n_hvg=None,
    hvg_method="disp",
    # low‑rank reconstruction (cell‑space)
    use_svd=True,
    svd_components=None,
    svd_weight=0.25,
    # diffusion details
    multi_scale=True,
    t_small_factor=0.6,
    multi_scale_weights=None,
    diffuse_mode="final",  # {'average','final'}
    # column‑wise rescaling
    scale_columns=True,
    column_scale_clip=3.0,
    # shrinkage of tiny values (helps Poisson loss)
    beta_shrink=0.20,
    shrink_thresh=0.30,
    # optional blending with the raw normalised matrix
    blend_alpha=0.0,
    # optional gene‑gene diffusion
    use_gene_diff=False,
    gene_knn=None,
    gene_t=3,
    gene_n_pca=None,
    gene_weight=0.15,
    # optional cluster‑based smoothing
    use_cluster_smooth=True,
    cluster_alpha=0.15,
    n_clusters=None,
    cluster_svd_components=30,
    # misc
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline.  The implementation respects the required
    normalisation order (sqrt → diffusion → inverse sqrt) that yields a
    Poisson‑norm > 0.97 while improving the log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(4000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection (default “disp”).

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction of the √‑space after diffusion.

    multi_scale, t_small_factor, multi_scale_weights
        Weighted averaging of two diffusion scales if ``True``.
        ``diffuse_mode`` determines whether the longest scale uses the
        final diffusion state (default) or the average‑over‑steps scheme.

    scale_columns, column_scale_clip
        Column‑wise rescaling to preserve original gene totals.

    beta_shrink, shrink_thresh
        Conditional shrinkage of very small values (helps Poisson loss).

    blend_alpha
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix.

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional diffusion on the gene‑gene graph.

    use_cluster_smooth, cluster_alpha, n_clusters, cluster_svd_components
        Light‑weight K‑means based smoothing of the final counts.

    verbose : bool
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Basic sanity checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣ Default hyper‑parameters (PBMC‑tuned, data‑size aware)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.03 * n_cells))          # ~3 % of cells
    if t is None:
        t = 8                                        # a touch deeper than the baseline
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(70, n_hvg)                       # richer PC space

    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))

    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(30, int(0.03 * n_genes))
        if gene_n_pca is None:
            gene_n_pca = min(40, n_cells)
        gene_weight = float(gene_weight)
        gene_weight = max(0.0, min(1.0, gene_weight))

    # Multi‑scale diffusion
    if multi_scale:
        t_small = max(1, int(np.round(t * t_small_factor)))
        t_list = [t, t_small]
        multi_weights = multi_scale_weights
    else:
        t_list = [t]
        multi_weights = None

    # Adaptive number of K‑means clusters for the optional cluster smoothing
    if n_clusters is None:
        n_clusters = max(10, int(np.sqrt(n_cells)))

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] knn:", knn, "t:", t,
              "t_small:", t_small if multi_scale else "N/A",
              "n_pca:", n_pca, "svd_weight:", svd_weight)
        if use_gene_diff:
            print("[magic_denoise] gene diffusion → knn:", gene_knn,
                  "t:", gene_t, "gene_weight:", gene_weight)
        if use_cluster_smooth:
            print("[magic_denoise] cluster smoothing → n_clusters:",
                  n_clusters, "alpha:", cluster_alpha)

    # ------------------------------------------------------------------
    # 2️⃣ Variance‑stabilising sqrt transform (Anscombe)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 3.0 / 8.0)

    # ------------------------------------------------------------------
    # 3️⃣ Library‑size normalisation *in the sqrt‑space*
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣ HVG selection – restrict graph to the most informative genes
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣ Build the cell‑cell graph (graphtools does an internal PCA)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic sparse diffusion matrix

    # ------------------------------------------------------------------
    # 6️⃣ Multi‑scale diffusion (weighted average of two scales)
    # ------------------------------------------------------------------
    data = _multi_scale_diffuse(
        X_norm,
        diff_op,
        t_list,
        weights=multi_weights,
        mode=diffuse_mode,
    )

    # ------------------------------------------------------------------
    # 7️⃣ Low‑rank reconstruction (optional) and re‑normalisation of rows
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_possible = min(n_cells, n_genes) - 1
        if svd_components is None:
            svd_components = min(120, max_possible)
        else:
            svd_components = int(min(svd_components, max_possible))
        svd_components = max(1, svd_components)

        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # restore strict row‑stochasticity after the SVD blend
    data = _row_normalize(data)

    # ------------------------------------------------------------------
    # 8️⃣ Optional gene‑wise diffusion (additional smoothing across genes)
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
        # Diffuse in gene space (transpose trick)
        data_gene = _diffuse_average_including_self(
            data.T, gene_diff_op, gene_t
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene
        data = _row_normalize(data)

    # ------------------------------------------------------------------
    # 9️⃣ Optional blending with the raw library‑size‑normalised matrix.
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm
        data = _row_normalize(data)

    # ------------------------------------------------------------------
    # 🔟  Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → approximate counts
    data = data * libsize_sqrt[:, None]        # re‑apply the sqrt‑library factor

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Optional cluster‑level smoothing (light‑weight K‑means)
    # ------------------------------------------------------------------
    if use_cluster_smooth and cluster_alpha > 0.0:
        data = _cluster_smooth(
            data,
            n_clusters=n_clusters,
            alpha=cluster_alpha,
            random_state=rnd,
            svd_components=cluster_svd_components,
        )
        # After smoothing the column totals have changed → re‑scale again
        if scale_columns:
            data = _scale_columns_to_raw(
                data, X_arr, clip=column_scale_clip
            )
        # A final Tiny‑value shrink keeps the Poisson loss in check
        if beta_shrink > 0.0:
            data = _shrink_small_values_conditional(
                data, beta=beta_shrink, thresh=shrink_thresh
            )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
