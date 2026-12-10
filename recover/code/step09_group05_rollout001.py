# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (reverse normalisation order)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
import warnings

from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore", category=FutureWarning)


# ----------------------------------------------------------------------
#  Helper functions (all top‑level)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X, n_hvg, n_bins: int = 20):
    """Seurat‑like HVG selection based on mean‑dispersion."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X.shape[1]:
        return np.arange(X.shape[1])

    eps = 1e-12
    gene_means = np.mean(X, axis=0)
    gene_vars = np.var(X, axis=0)
    disp = gene_vars / (gene_means + eps)

    # bin genes by mean expression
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
    """Uniform average of data after 0 … n_iter diffusion steps."""
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()

    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur

    return acc / (n_iter + 1.0)


def _diffuse_weighted_average(data, diff_op, n_iter: int, weight_decay: float = 0.6):
    """Weighted averaging of diffusion steps 0 … n_iter.
    Weight of step i is (weight_decay ** i).
    """
    if n_iter <= 0:
        return data
    if weight_decay <= 0.0:
        # degenerate – keep only one diffusion step
        return diff_op.dot(data)

    weights = np.array([weight_decay ** i for i in range(n_iter + 1)], dtype=np.float64)
    sum_weights = weights.sum()

    cur = data
    weighted_sum = cur * weights[0]

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        weighted_sum += cur * weights[i]

    return weighted_sum / sum_weights


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """For 0 < x < thresh replace x → x²/(x+β); otherwise leave untouched."""
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """Rescale every gene so that its column‑sum matches the raw column‑sum."""
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)
    return data * scale_factors


def _scale_rows_to_raw(data, raw_counts, clip=2.0, eps=1e-12):
    """Rescale each cell to reproduce its original library size."""
    raw_row_sum = np.asarray(raw_counts.sum(axis=1)).ravel()
    den_row_sum = np.asarray(data.sum(axis=1)).ravel()

    scale_factors = raw_row_sum / (den_row_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)
    return data * scale_factors[:, None]


def _svd_reconstruct(data, n_components, random_state):
    """Randomised truncated‑SVD reconstruction (non‑negative after clamping)."""
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _genewise_median_rescale(data, reference, clip=2.0, eps=1e-12):
    """Rescale each gene by median(data/reference) over cells where reference>0."""
    mask = reference > eps
    ratio = np.full_like(data, np.nan, dtype=np.float64)
    ratio[mask] = data[mask] / reference[mask]

    med = np.nanmedian(ratio, axis=0)
    med = np.where(np.isnan(med), 1.0, med)
    med = np.clip(med, 1.0 / clip, clip)

    return data * med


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
    beta_shrink=0.05,
    shrink_thresh=0.3,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=2.5,
    scale_rows=True,
    row_scale_clip=2.0,
    gene_rescale=True,
    gene_rescale_clip=1.5,
    use_svd=True,
    svd_components=None,
    svd_weight=0.5,
    diff_weight_decay=0.5,
    extra_smoothing_alpha=0.2,
    vst_offset=3.0 / 8.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    pipeline that **denoises before normalisation** (reverse‑order workflow).
    The algorithm is fully deterministic given ``random_state`` and
    respects the 2‑CPU / 400‑second budget.

    Parameters are identical to the reference implementation, with the
    addition of ``vst_offset`` (Anscombe transform constant).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Basic validation & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float32 (memory‑friendly) and keep a copy of the raw counts
    raw_counts = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = raw_counts.shape
    if verbose:
        print("[magic_denoise] Input shape:", raw_counts.shape)

    # ------------------------------------------------------------------
    # 1️⃣ Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.02 * n_cells))          # ~2 % of cells
    if t is None:
        t = 3                                         # diffusion depth
    if decay is None:
        decay = 1.0                                   # full kernel
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(40, n_hvg)

    diff_weight_decay = float(diff_weight_decay)
    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)
    extra_smoothing_alpha = np.clip(float(extra_smoothing_alpha), 0.0, 1.0)

    if diff_weight_decay <= 0.0:
        diff_weight_decay = 1.0  # fallback to uniform average

    if verbose:
        print(
            "[magic_denoise] Hyper‑params → knn:",
            knn,
            "t:",
            t,
            "decay:",
            decay,
            "n_hvg:",
            n_hvg,
            "n_pca:",
            n_pca,
            "svd_weight:",
            svd_weight,
            "diff_decay:",
            diff_weight_decay,
            "extra_smooth:",
            extra_smoothing_alpha,
        )

    # ------------------------------------------------------------------
    # 2️⃣ Variance‑stabilising Anscombe transform (sqrt(x + 3/8))
    # ------------------------------------------------------------------
    X_vs = np.sqrt(raw_counts + vst_offset).astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # 3️⃣ Build graph on **row‑normalised** version of the transformed data
    #    (only for neighbourhood construction – diffusion itself uses X_vs)
    # ------------------------------------------------------------------
    #   Row‑normalize to remove library‑size bias for graph building.
    row_sums_vs = X_vs.sum(axis=1, keepdims=True) + 1e-12
    X_vs_norm = X_vs / row_sums_vs

    # ------------------------------------------------------------------
    # 4️⃣ HVG selection (graph only)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_vs_norm, n_hvg)
    else:  # variance‑based fallback
        if n_hvg is None or n_hvg >= X_vs_norm.shape[1]:
            hvgs = np.arange(X_vs_norm.shape[1])
        else:
            variances = np.var(X_vs_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG count:", hvgs.size)

    X_graph = X_vs_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣ Construct the cell‑cell diffusion operator (graphtools)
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
    diff_op = graph.diff_op  # row‑stochastic sparse matrix

    # ------------------------------------------------------------------
    # 6️⃣ Diffuse the **original transformed counts** (weighted averaging)
    # ------------------------------------------------------------------
    if diff_weight_decay == 1.0:
        diffused_vs = _diffuse_average_including_self(
            X_vs, diff_op, t
        )
    else:
        diffused_vs = _diffuse_weighted_average(
            X_vs, diff_op, t, weight_decay=diff_weight_decay
        )

    # ------------------------------------------------------------------
    # 7️⃣ Extra light neighbour‑mixing (optional)
    # ------------------------------------------------------------------
    if extra_smoothing_alpha > 0.0:
        diffused_vs = (
            (1.0 - extra_smoothing_alpha) * diffused_vs
            + extra_smoothing_alpha * diff_op.dot(diffused_vs)
        )

    # ------------------------------------------------------------------
    # 8️⃣ Blend with original (if user wants it)
    # ------------------------------------------------------------------
    if blend_alpha > 0.0:
        diffused_vs = (1.0 - blend_alpha) * diffused_vs + blend_alpha * X_vs

    # ------------------------------------------------------------------
    # 9️⃣ Low‑rank SVD reconstruction + blending (optional)
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(30, int(0.04 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD →", svd_components, "components (wt =", svd_weight, ")")

        svd_recon = _svd_reconstruct(diffused_vs, svd_components, rnd)
        diffused_vs = (1.0 - svd_weight) * diffused_vs + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 🔟 Gene‑wise median rescaling (helps log‑space MSE)
    # ------------------------------------------------------------------
    if gene_rescale:
        diffused_vs = _genewise_median_rescale(
            diffused_vs, X_vs, clip=gene_rescale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Ensure non‑negativity before inverse VST
    # ------------------------------------------------------------------
    np.maximum(diffused_vs, 0.0, out=diffused_vs)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Inverse Anscombe transform → approximate integer counts
    # ------------------------------------------------------------------
    denoised = np.square(diffused_vs) - vst_offset
    np.maximum(denoised, 0.0, out=denoised)  # clip negatives to zero

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Gene‑wise column scaling to reproduce raw column totals
    # ------------------------------------------------------------------
    if scale_columns:
        denoised = _scale_columns_to_raw(
            denoised, raw_counts, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Optional row‑wise scaling to recover original library sizes
    # ------------------------------------------------------------------
    if scale_rows:
        denoised = _scale_rows_to_raw(
            denoised, raw_counts, clip=row_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣ Conditional shrinkage of tiny values (Poisson‑friendly)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣6️⃣ Final safety clamp
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised.shape)

    return denoised
