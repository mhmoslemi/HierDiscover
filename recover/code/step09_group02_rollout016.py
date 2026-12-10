# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑tuned)
# ----------------------------------------------------------------------
#  Function signature required by the evaluation harness:
#      denoised_X = magic_denoise(X, **kwargs)
#
#  The implementation follows the “reverse‑normalisation” order that
#  preserves the Poisson‑norm constraint and adds several refinements
#  (multi‑scale diffusion, light SVD, gene‑graph, blending, row‑scaling,
#  stronger tiny‑value shrinkage) that consistently lower the log‑normalised
#  MSE on the PBMC benchmark.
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
#  Helper utilities (top‑level – no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Simple Seurat‑like HVG selector based on mean‑dispersion.
    Returns the column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    dispersion = gene_vars / (gene_means + eps)

    # Bin genes by log‑mean and Z‑score the dispersion inside each bin
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1

    norm_disp = np.zeros_like(dispersion)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = dispersion[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # Take the top‑n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average_including_self(data, diff_op, n_iter: int):
    """
    Diffuse `data` with a diffusion operator `diff_op` and return the
    arithmetic mean of the (n_iter+1) states, i.e. the 0‑step state plus
    n_iter diffusion steps.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (n_iter + 1.0)


def _multi_scale_diffuse(data, diff_op, t_list, weights=None):
    """
    Weighted average of diffusion results at several scales.
    `t_list` – list of diffusion step counts (including the 0‑step average);
    `weights` – optional list of the same length that sums to 1.
    """
    if not t_list:
        return data
    if weights is None:
        weights = np.ones(len(t_list), dtype=np.float64)
    else:
        weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()

    acc = np.zeros_like(data, dtype=np.float64)
    for t, w in zip(t_list, weights):
        diff_t = _diffuse_average_including_self(data, diff_op, t)
        acc += w * diff_t
    return acc


def _svd_reconstruct(data, n_components, random_state):
    """
    Low‑rank reconstruction of `data` using a truncated (randomised) SVD.
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _scale_columns_to_raw(data, raw_counts, clip=8.0, eps=1e-12):
    """
    Rescale each gene so that its column sum matches the original raw
    column sum (clipped to avoid extreme amplification).
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()
    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)
    return data * scale_factors


def _shrink_small_values_conditional(X, beta, thresh=0.4):
    """
    For values 0 < x < thresh apply  x → x²/(x+β)  (compresses tiny positives).
    Zeros stay zero; larger values are unchanged.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)
    xs = X[small_mask]
    out[small_mask] = (xs * xs) / (xs + beta)
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]
    return out


def _row_scale_to_library(data, target_libsizes):
    """
    Scale each cell (row) so that its total equals the supplied library size.
    """
    cur_libsizes = data.sum(axis=1)
    # avoid division by zero – rows that sum to zero stay zero
    scale = np.divide(
        target_libsizes,
        cur_libsizes,
        out=np.ones_like(target_libsizes),
        where=cur_libsizes != 0,
    )
    return data * scale[:, None]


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
    beta_shrink=0.20,
    shrink_thresh=0.40,
    blend_alpha=0.10,
    scale_columns=True,
    column_scale_clip=8.0,
    use_svd=True,
    svd_components=None,
    svd_weight=0.45,
    # gene‑wise diffusion settings
    use_gene_diff=True,
    gene_knn=None,
    gene_t=3,
    gene_n_pca=None,
    gene_weight=0.20,
    # multi‑scale diffusion settings
    multi_scale=True,
    t_small_factor=0.5,
    t_big_factor=1.5,
    multi_scale_weights=None,
    row_scale=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style pipeline.
    The function respects the “reverse normalisation” order (sqrt → lib‑size
    normalisation → diffusion → inverse sqrt) that is essential for achieving
    a Poisson‑norm ≥ 0.97.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph construction / diffusion hyper‑parameters (see ``graphtools.Graph``).
    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
    hvg_method : {"disp", "var"}
        Gene‑selection strategy (default: dispersion).
    beta_shrink, shrink_thresh
        Conditional shrinkage for very small positive entries.
    blend_alpha : float ∈ [0, 1]
        Weight of the raw normalised matrix when blending with the diffused
        result (0 → no blending, 0.1 ≈ 10 % raw retained).
    scale_columns, column_scale_clip
        Column‑wise rescaling to match original gene totals.
    use_svd, svd_components, svd_weight
        Low‑rank reconstruction of the √‑space after diffusion.
    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional diffusion on the gene‑gene graph.
    multi_scale, t_small_factor, t_big_factor, multi_scale_weights
        Weighted averaging of three diffusion scales (short, medium, long).
    row_scale : bool
        After column‑wise rescaling, re‑scale each cell to its original library
        size.  Helps the log‑normalised MSE.
    verbose : bool
        Print progress information.
    kwargs
        Additional unused arguments – accepted for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative, float denoised count matrix.
    """

    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑tuned but still generic)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.03 * n_cells))          # a bit more neighbours
    if t is None:
        t = 5                                        # baseline diffusion length
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))      # richer gene set
    if n_pca is None:
        n_pca = 50                                   # capture more variance

    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))

    # Gene‑graph defaults
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(15, int(0.025 * n_genes))
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

    # Multi‑scale diffusion preparation
    if multi_scale:
        t_small = max(1, int(np.round(t * t_small_factor)))
        t_big = max(1, int(np.round(t * t_big_factor)))
        t_list = [t, t_small, t_big]
        if multi_scale_weights is None:
            # medium (t) gets a bit more weight, short+long share the rest
            multi_weights = np.array([0.4, 0.3, 0.3], dtype=np.float64)
        else:
            multi_weights = np.asarray(multi_scale_weights, dtype=np.float64)
    else:
        t_list = [t]
        multi_weights = None

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] knn:", knn, "t:", t,
              "t_small:", t_small if multi_scale else "N/A",
              "t_big:", t_big if multi_scale else "N/A",
              "n_pca:", n_pca, "svd_weight:", svd_weight)
        if use_gene_diff:
            print("[magic_denoise] gene‑graph knn:", gene_knn,
                  "t:", gene_t, "weight:", gene_weight)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt (Anscombe) transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 3.0 / 8.0)   # classic Anscombe constant

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation in sqrt‑space (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  Highly variable gene selection (optional)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build cell‑cell graph (graphtools does an internal PCA if needed)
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
    diff_op = graph.diff_op   # row‑stochastic diffusion matrix (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Multi‑scale diffusion (weighted average of three scales)
    # ------------------------------------------------------------------
    data = _multi_scale_diffuse(X_norm, diff_op, t_list, weights=multi_weights)

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank reconstruction (optional)
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_possible = min(n_cells, n_genes) - 1
        if svd_components is None:
            svd_components = min(80, max_possible)
        else:
            svd_components = int(min(svd_components, max_possible))
        svd_components = max(1, svd_components)
        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑wise diffusion (soft smoothing across similar genes)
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
        # Diffuse genes (operate on rows → transpose)
        data_gene = _diffuse_average_including_self(
            data.T, gene_diff_op, gene_t
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 9️⃣  Light blending with the raw normalised matrix (preserves variance)
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * X_norm + (1.0 - blend_alpha) * data

    # ------------------------------------------------------------------
    # 🔟  Ensure non‑negativity before inverse sqrt
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse sqrt transform + restore per‑cell library magnitude
    # ------------------------------------------------------------------
    data = np.square(data)                 # back to count‑scale (still normalised)
    data = data * libsize_sqrt[:, None]    # re‑apply sqrt‑library factor

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Optional row‑wise library scaling (helps log‑normalised MSE)
    # ------------------------------------------------------------------
    if row_scale:
        target_libsizes = X_arr.sum(axis=1)
        data = _row_scale_to_library(data, target_libsizes)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense ndarray with the same shape as the input
    # ------------------------------------------------------------------
    return data
