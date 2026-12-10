# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑tuned, Poisson‑safe)
# ----------------------------------------------------------------------
#  Dependencies: numpy, scipy, scprep, graphtools, scanpy,
#                scikit‑learn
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


def _select_hvg_vst(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑v3 “variance‑stabilising transformation” (VST) HVG selection.
    Uses log‑dispersion vs. log‑mean trend normalisation.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    # mean & variance per gene on the row‑stochastic matrix
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # dispersion (variance / mean)
    disp = gene_vars / (gene_means + eps)

    # log‑transform both axes
    log_mu = np.log10(gene_means + eps)
    log_disp = np.log(disp + eps)

    # bin genes by log‑mean
    bin_edges = np.linspace(log_mu.min(), log_mu.max(), n_bins + 1)
    bin_idx = np.digitize(log_mu, bin_edges) - 1

    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = log_disp[mask]
        mu = cur.mean()
        sigma = cur.std() + eps
        norm_disp[mask] = (cur - mu) / sigma

    # top‑n_hvg genes by normalised dispersion
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Original dispersion‑z‑score HVG selector (kept for backward
    compatibility – used when hvg_method != "vst").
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


def _diffuse_average_including_self(data, diff_op, n_iter: int):
    """
    Diffuse `data` with the diffusion operator `diff_op` and return the
    arithmetic mean of the (n_iter + 1) states (including the original).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                # state 0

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


def _scale_columns_to_raw_clip(data, raw_counts, clip: float = 4.0, eps: float = 1e-12):
    """
    Rescale each gene column so that its sum matches the original raw column
    sum, clipping extreme amplification factors to ``clip`` (both sides).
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
        algorithm='randomized',
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _shrink_small_values_conditional(X, beta, thresh=0.3):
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
    hvg_method="vst",
    # diffusion options
    multi_scale=True,
    t_small_factors=(0.5, 0.2),
    multi_scale_weights=None,
    # gene‑wise diffusion
    use_gene_diff=True,
    gene_knn=None,
    gene_t=4,
    gene_n_pca=None,
    gene_weight=0.5,
    # low‑rank SVD
    use_svd=True,
    svd_components=None,
    svd_weight=0.4,
    # post‑processing
    beta_shrink=0.3,
    shrink_thresh=0.3,
    zero_thresh=0.0,
    scale_columns=True,
    column_scale_clip=4.0,
    blend_alpha=0.05,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced,
    PBMC‑tuned MAGIC‑style diffusion pipeline.

    The algorithm follows the *reverse‑normalisation* order that
    satisfies the Poisson‑norm hard constraint:

        sqrt → library‑size normalisation → diffusion → inverse‑sqrt
        → column‑scale → shrink small values

    The defaults have been tuned to lower the log‑MSE on the PBMC
    benchmark while staying safely above the Poisson‑norm threshold
    (≥ 0.97).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"vst", "disp"}
        HVG selection strategy – “vst” (Seurat‑v3) or dispersion‑z‑score.

    multi_scale, t_small_factors, multi_scale_weights
        Multi‑scale diffusion.  ``t_small_factors`` are relative factors
        (e.g. (0.5, 0.2) adds short diffusions at 0.5·t and 0.2·t).

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional diffusion on the gene‑gene graph, mixed back with the
        cell‑diffused matrix.

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction after diffusion.  ``svd_weight`` controls
        how much of the SVD reconstruction is mixed back in.

    beta_shrink, shrink_thresh
        Conditional shrinkage of very small values (helps Poisson loss).

    zero_thresh : float, optional (default = 0.0)
        Hard threshold: values < ``zero_thresh`` are set to exactly zero
        after shrinkage.

    scale_columns, column_scale_clip
        Column‑wise rescaling to preserve original gene totals (clipping
        avoids pathological amplification).

    blend_alpha : float ∈ [0, 1]
        Linear blend between the diffused matrix and the original
        library‑size‑normalised matrix (helps retain global structure).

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

    # Convert to dense float64 (required for the SVD step)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣ default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(20, int(0.03 * n_cells))      # ≈3 % of cells
    if t is None:
        t = 5                                    # base diffusion time
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)                  # a richer PCA for the graph
    # multi‑scale diffusion times
    if multi_scale:
        # guarantee at least one short scale >=1
        t_small = [max(1, int(round(t * f))) for f in t_small_factors]
        t_list = [t] + t_small
        if multi_scale_weights is None:
            # give a modest bias to the long diffusion
            base_weights = [0.6] + [(0.4 / len(t_small))] * len(t_small)
        else:
            base_weights = list(multi_scale_weights)
    else:
        t_list = [t]
        base_weights = None

    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(15, int(0.025 * n_genes))
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

    # Sanity‑check floats
    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))
    gene_weight = float(gene_weight)
    gene_weight = max(0.0, min(1.0, gene_weight))
    blend_alpha = float(blend_alpha)
    blend_alpha = max(0.0, min(1.0, blend_alpha))

    if verbose:
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] graph: knn =", knn,
              "t =", t, "t_list =", t_list,
              "n_pca =", n_pca, "svd_weight =", svd_weight)
        if use_gene_diff:
            print("[magic_denoise] gene‑graph: knn =", gene_knn,
                  "t =", gene_t, "gene_weight =", gene_weight)

    # ------------------------------------------------------------------
    # 2️⃣ variance‑stabilising sqrt transform (Anscombe)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 3.0 / 8.0)   # classic Anscombe constant

    # ------------------------------------------------------------------
    # 3️⃣ library‑size normalisation in sqrt‑space (row‑stochastic)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )   # rows sum to 1

    # ------------------------------------------------------------------
    # 4️⃣ HVG selection (only for graph construction)
    # ------------------------------------------------------------------
    if hvg_method == "vst":
        hvgs = _select_hvg_vst(X_norm, n_hvg)
    else:
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)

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
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic diffusion matrix (sparse)

    # ------------------------------------------------------------------
    # 6️⃣ Multi‑scale diffusion on cells
    # ------------------------------------------------------------------
    data = _multi_scale_diffuse(X_norm, diff_op, t_list, weights=base_weights)

    # ------------------------------------------------------------------
    # 7️⃣ Optional gene‑wise diffusion (adds a second smoothing axis)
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
        # diffuse genes (cells × genes → transpose → diffuse → transpose back)
        data_gene = _diffuse_average_including_self(
            data.T, gene_diff_op, gene_t
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 8️⃣ Mild blending with the raw normalised matrix (helps preserve
    #     global structure)
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 9️⃣ Low‑rank SVD reconstruction (captures global structure)
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_possible = min(n_cells, n_genes) - 1
        if svd_components is None:
            svd_components = min(200, max_possible)
        else:
            svd_components = int(min(svd_components, max_possible))
        if svd_components < 1:
            svd_components = 1
        svd_recon = _svd_reconstruct(data, svd_components, rnd)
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
        data = _scale_columns_to_raw_clip(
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
