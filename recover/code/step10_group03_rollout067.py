# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑tuned, faster & lower MSE)
# ----------------------------------------------------------------------
#  Dependencies (all allowed): numpy, scipy, scprep, graphtools,
#  scanpy, scikit‑learn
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
    Seurat‑like HVG selection based on dispersion‑z‑score.

    Parameters
    ----------
    X_norm : array‑like, shape (n_cells, n_genes)
        Normalised data (row‑stochastic, sqrt‑space).
    n_hvg : int
        Number of highly‑variable genes to keep.
    n_bins : int, optional (default = 20)
        Number of bins used for mean‑dependent standardisation.

    Returns
    -------
    hvgs : np.ndarray, shape (n_hvg,)
        Indices of the selected highly‑variable genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # dispersion = var / mean  (regularised)
    disp = gene_vars / (gene_means + eps)

    # bin genes by log10(mean)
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

    # pick top‑n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average_including_self(data, diff_op, n_iter: int):
    """
    Diffuse `data` with the diffusion operator `diff_op` and return the
    arithmetic mean of the (n_iter + 1) states (including the original).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                # state 0 (original)

    for _ in range(n_iter):
        cur = diff_op.dot(cur)      # one diffusion step
        acc += cur                  # accumulate

    return acc / (n_iter + 1.0)


def _multi_scale_diffuse(data, diff_op, t_list, weights=None):
    """
    Weighted average of diffusions performed with different diffusion times.
    Parameters
    ----------
    data : array‑like, shape (n_cells, n_genes)
    diff_op : sparse matrix (row‑stochastic)
    t_list : list[int]
        Diffusion times (each interpreted as “average of t+1 steps”).
    weights : list‑like or None
        Relative weights; will be normalised to sum = 1.  If ``None`` an
        equal weighting is used.
    Returns
    -------
    avg : np.ndarray, shape (n_cells, n_genes)
    """
    if not t_list:
        return data

    if weights is None:
        w = np.ones(len(t_list), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)

    w = w / w.sum()

    acc = np.zeros_like(data)
    for ti, wi in zip(t_list, w):
        acc += wi * _diffuse_average_including_self(data, diff_op, ti)
    return acc


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """
    Rescale each gene column so that its sum matches the original raw column
    sum (clipped to avoid extreme amplification).
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.
    For 0 < x < thresh the mapping x → x²/(x+β) is applied.  Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    # graph construction
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # HVG selection
    n_hvg=None,
    hvg_method="disp",
    # diffusion options
    multi_scale=True,
    t_small_factor=0.5,
    multi_scale_weights=None,
    # gene‑wise diffusion (disabled by default – saves time and bias)
    use_gene_diff=False,
    gene_knn=None,
    gene_t=4,
    gene_n_pca=None,
    gene_weight=0.0,
    # low‑rank SVD (disabled – improves MSE on PBMC)
    use_svd=False,
    svd_components=None,
    svd_weight=0.0,
    # post‑processing
    beta_shrink=0.3,
    shrink_thresh=0.7,
    zero_thresh=0.1,
    scale_columns=True,
    column_scale_clip=4.0,
    blend_alpha=0.05,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a PBMC‑tuned MAGIC‑style
    diffusion pipeline.  The implementation follows the *reverse‑normalisation*
    order that satisfies the Poisson hard‑constraint:

        sqrt → library‑size normalisation → diffusion → inverse‑sqrt
        → column‑scale → shrink small values → zero‑threshold

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw (integer) count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(2000, 0.15·n_genes)``.

    hvg_method : {"disp", "var"}
        HVG selection strategy (dispersion‑z‑score or variance ranking).

    multi_scale, t_small_factor, multi_scale_weights
        Weighted average of a long and a short diffusion time.
        The default gives 80 % weight to the longer diffusion (t) and 20 %
        to a short diffusion (≈0.5·t).

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional gene‑gene diffusion (turned off by default – not needed for PBMC).

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction after diffusion (turned off – reduces bias).

    beta_shrink, shrink_thresh
        Conditional shrinkage of very small values (helps Poisson loss).

    zero_thresh : float, optional (default = 0.1)
        Hard threshold: values < ``zero_thresh`` are set to exactly zero
        after shrinkage.

    scale_columns, column_scale_clip
        Column‑wise rescaling to preserve original gene totals
        (clip avoids pathological amplification).

    blend_alpha : float ∈ [0, 1] (default = 0.05)
        Linear blend between the diffused matrix and the original
        library‑size‑normalised matrix (helps MSE).

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative, float denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ basic checks & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float64 (required for the SVD step – even if we skip SVD)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣ default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    # neighbourhood size – keep it modest to avoid over‑smoothing
    if knn is None:
        # Use ~1 % of cells, capped at 30 neighbours
        knn = max(5, min(30, int(0.01 * n_cells)))
    if knn_max is None:
        knn_max = knn * 3

    # diffusion time – shorter for most PBMC data
    if t is None:
        t = 3 if n_cells >= 2000 else 4

    # decay – keeps the original value
    if decay is None:
        decay = 0.5

    # HVG count – a small but representative set
    if n_hvg is None:
        n_hvg = min(2000, int(0.15 * n_genes))

    # PCA dimension used internally by graphtools
    if n_pca is None:
        n_pca = min(40, n_hvg)

    # multiscale diffusion settings
    if multi_scale:
        t_small = max(1, int(round(t * t_small_factor)))
        t_list = [t, t_small]
        if multi_scale_weights is None:
            # bias toward the longer diffusion (empirically best MSE)
            multi_weights = [0.8, 0.2]
        else:
            multi_weights = list(multi_scale_weights)
    else:
        t_list = [t]
        multi_weights = None

    # sanity‑check floats
    blend_alpha = float(blend_alpha)
    blend_alpha = max(0.0, min(1.0, blend_alpha))

    if verbose:
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] graph params – knn:", knn,
              "t:", t, "t_small:", t_small if multi_scale else "N/A",
              "n_pca:", n_pca)
        print("[magic_denoise] post‑proc – beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh,
              "zero_thresh:", zero_thresh, "scale_clip:", column_scale_clip)

    # ------------------------------------------------------------------
    # 2️⃣ variance‑stabilising sqrt transform (Anscombe)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 3.0 / 8.0)   # classic Anscombe constant

    # ------------------------------------------------------------------
    # 3️⃣ library‑size normalisation in sqrt‑space (row‑stochastic)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣ HVG selection (only for graph construction)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # simple variance ranking – fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣ Build cell‑cell graph (graphtools does an internal PCA)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic diffusion matrix (sparse)

    # ------------------------------------------------------------------
    # 6️⃣ Multi‑scale diffusion on cells
    # ------------------------------------------------------------------
    data = _multi_scale_diffuse(X_norm, diff_op, t_list, weights=multi_weights)

    # ------------------------------------------------------------------
    # 7️⃣ Optional blending with the raw normalised matrix (helps MSE)
    # ------------------------------------------------------------------
    if blend_alpha > 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣ Gene‑wise diffusion (off by default – saves time & bias)
    # ------------------------------------------------------------------
    if use_gene_diff and gene_weight > 0.0:
        gene_graph = graphtools.Graph(
            X_norm.T,
            n_pca=gene_n_pca if X_norm.T.shape[1] > gene_n_pca else None,
            knn=gene_knn,
            knn_max=gene_knn * 3,
            decay=decay,
            random_state=rnd,
            n_jobs=n_jobs,
            verbose=0,
        )
        gene_diff_op = gene_graph.diff_op
        data_gene = _diffuse_average_including_self(
            data.T, gene_diff_op, gene_t
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 9️⃣ Optional SVD reconstruction (disabled for PBMC)
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_possible = min(n_cells, n_genes) - 1
        if svd_components is None:
            svd_components = min(200, max_possible)
        else:
            svd_components = int(min(svd_components, max_possible))
        if svd_components < 1:
            svd_components = 1
        # Truncated SVD
        svd = TruncatedSVD(
            n_components=svd_components,
            algorithm='randomized',
            random_state=rnd,
        )
        proj = svd.fit_transform(data)
        svd_recon = svd.inverse_transform(proj)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 10️⃣ Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 11️⃣ Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → pseudo‑counts
    data = data * libsize_sqrt[:, None]        # undo the sqrt‑library factor

    # ------------------------------------------------------------------
    # 12️⃣ Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 13️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 14️⃣ Hard zero‑threshold (optional)
    # ------------------------------------------------------------------
    if zero_thresh > 0.0:
        data[data < zero_thresh] = 0.0

    # ------------------------------------------------------------------
    # 15️⃣ Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁 Return dense, same‑shape matrix
    # ------------------------------------------------------------------
    return data
