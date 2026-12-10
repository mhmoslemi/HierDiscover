# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata as ad
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_squared_error

# --------------------------------------------------------------
#  Helper functions – all top‑level as required
# --------------------------------------------------------------

def _select_hvg_variance(X_norm, n_hvg):
    """Fallback: select the most variable genes by simple variance."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])
    variances = np.var(X_norm, axis=0)
    return np.argpartition(-variances, n_hvg - 1)[:n_hvg]


def _select_hvg_seurat(X_norm, n_hvg, n_bins=20, min_disp=0.5):
    """
    Seurat‑style highly‑variable‑gene selection.
    Uses dispersion (variance / mean) normalised in bins of mean expression.
    Returns column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # gene‑wise moments
    mean = np.mean(X_norm, axis=0)
    var = np.var(X_norm, axis=0)
    # avoid division by zero
    mean_eps = np.where(mean == 0, 1e-12, mean)
    disp = var / mean_eps

    # bin genes by mean expression
    bins = np.linspace(np.min(mean), np.max(mean), n_bins + 1)
    bin_idx = np.digitize(mean, bins) - 1  # 0‑based bins
    # compute Z‑score of dispersion within each bin
    disp_z = np.zeros_like(disp)
    for b in range(n_bins):
        mask = bin_idx == b
        if not np.any(mask):
            continue
        disp_bin = disp[mask]
        mu = np.mean(disp_bin)
        sigma = np.std(disp_bin)
        # guard against zero sigma
        if sigma == 0:
            sigma = 1e-12
        disp_z[mask] = (disp_bin - mu) / sigma

    # keep only genes with sufficiently large normalized dispersion
    good = disp_z > min_disp
    if np.count_nonzero(good) < n_hvg:
        # not enough good genes – fall back to top‑dispersion
        good = np.ones_like(disp_z, dtype=bool)

    # select the top‑n_hvg genes by disp_z
    candidate_idx = np.where(good)[0]
    if candidate_idx.size <= n_hvg:
        return candidate_idx
    # argpartition on negative values gives largest first
    top_idx = np.argpartition(-disp_z[candidate_idx], n_hvg - 1)[:n_hvg]
    return candidate_idx[top_idx]


def _cumulative_diffuse(data, diff_op, n_iter):
    """Cumulative‑average diffusion: (I + P + … + Pⁿ)/(n+1) @ data."""
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (n_iter + 1)


def _iterative_diffuse(data, diff_op, n_iter):
    """Iterative diffusion without averaging (Pⁿ @ data)."""
    out = data.copy()
    for _ in range(n_iter):
        out = diff_op.dot(out)
    return out


def _multi_scale_diffuse(
    data,
    diff_op,
    t_small,
    t_large,
    weights,
    cumulative=True,
):
    """
    Convex combination of short‑range diffusion, long‑range diffusion and
    the raw matrix.
    """
    w_small, w_large, w_raw = weights
    total = w_small + w_large + w_raw
    if total == 0:
        raise ValueError("At least one multi‑scale weight must be > 0")
    w_small, w_large, w_raw = w_small / total, w_large / total, w_raw / total

    if cumulative:
        diff_small = _cumulative_diffuse(data, diff_op, t_small)
        diff_large = _cumulative_diffuse(data, diff_op, t_large)
    else:
        diff_small = _iterative_diffuse(data, diff_op, t_small)
        diff_large = _iterative_diffuse(data, diff_op, t_large)

    return w_small * diff_small + w_large * diff_large + w_raw * data


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using truncated SVD.
    The result is forced back to a stochastic matrix (rows sum to 1).
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy(), 0.0
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)                # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)          # (n_cells, n_genes)
    np.maximum(X_approx, 0, out=X_approx)          # clip negatives
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]                   # re‑normalise rows
    var_expl = svd.explained_variance_ratio_.sum()
    return X_approx, var_expl


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.2,
    clip_max=5.0,
):
    """
    Rescale each gene so that its global proportion matches the original
    data (the scaling used by the original MAGIC implementation).
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _shrink_small_values(X, beta=0.015, thresh=0.8):
    """
    Conditional shrinkage of very small positive entries.
    Mapping for 0 < x < `thresh`:
        x → x² / (x + β)
    Zero stays zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger positive values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _determine_svd_alpha(var_explained, min_alpha=0.1, max_alpha=0.9):
    """
    Adaptive weighting for the diffusion vs. low‑rank blend.

    ``var_explained`` is the cumulative variance explained by the low‑rank
    approximation (0 ≤ var_explained ≤ 1).  When the data are highly
    low‑dimensional we want to rely more on the low‑rank component
    (small ``svd_alpha``).  Conversely, for noisy data we favour the
    diffusion (large ``svd_alpha``).

    The function returns a value in ``[min_alpha, max_alpha]``.
    """
    svd_alpha = 1.0 - var_explained
    return np.clip(svd_alpha, min_alpha, max_alpha)


def _adaptive_multi_scale_weights(var_expl, base_weights):
    """
    Adjust the three multi‑scale weights (short, long, raw) depending on
    how much variance the low‑rank SVD explains.

    - If the data are already low‑dimensional (high ``var_expl``) we put
      more emphasis on the raw component to avoid over‑smoothing.
    - If the data look noisy (low ``var_expl``) we emphasise the short‑range
      diffusion and reduce the raw contribution.
    """
    w_small, w_large, w_raw = base_weights
    if var_expl > 0.75:
        # well‑behaved data → keep more raw signal
        w_small, w_large, w_raw = 0.2, 0.3, 0.5
    elif var_expl > 0.5:
        # moderate case → original defaults
        w_small, w_large, w_raw = 0.3, 0.5, 0.2
    else:
        # noisy data → strong smoothing, little raw
        w_small, w_large, w_raw = 0.4, 0.5, 0.1
    return (w_small, w_large, w_raw)


def _adaptive_shrink_params(var_expl, default_beta, default_thresh):
    """
    Make the shrinkage of tiny values stronger when the low‑rank SVD
    explains little variance (i.e. the data are noisy).  Returns
    ``(beta, thresh)``.
    """
    if var_expl > 0.7:
        # well‑behaved data → be gentle
        return max(0.008, default_beta * 0.5), min(0.6, default_thresh * 0.75)
    elif var_expl < 0.4:
        # noisy data → stronger shrinkage
        return min(0.03, default_beta * 2), max(0.9, default_thresh * 1.25)
    else:
        return default_beta, default_thresh


def _rescale_cells_to_libsize(matrix, target_libsizes):
    """
    After gene‑wise scaling the overall library size of each cell may have
    changed.  This function rescales each cell so that its total sum matches
    the original library size.
    """
    cur_libsize = matrix.sum(axis=1)
    # avoid division by zero
    cur_libsize[cur_libsize == 0] = 1.0
    scale = target_libsizes / cur_libsize
    matrix *= scale[:, None]
    return matrix


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # -------------------- new / exposed knobs --------------------
    n_hvg=None,                     # number of highly‑variable genes for graph construction
    beta_shrink=0.015,
    shrink_thresh=0.8,
    blend_alpha=None,               # weight of diffused matrix vs raw‑norm (auto if None)
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_components=None,
    svd_alpha=None,                # None → adaptive
    multi_scale_weights=(0.3, 0.5, 0.2),
    t_small=None,
    inverse_transform='raw',
    auto_tune=True,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    The remaining arguments are described in the original implementation.
    Several of them are now *adaptive* when ``auto_tune=True``.
    """
    # ----------------------------------------------------------
    # 0️⃣ Basic validation & conversion
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣ Default hyper‑parameters (may be overridden later)
    # ----------------------------------------------------------
    # knn: at least 30 neighbours, otherwise 3 % of cells (but not more than n_cells‑1)
    if knn is None:
        knn = max(30, int(0.03 * n_cells))
    knn = min(knn, n_cells - 1)

    # diffusion time
    if t is None:
        t = 4

    if decay is None:
        decay = 0.2

    if knn_max is None:
        knn_max = knn * 5

    if n_pca is None:
        n_pca = min(50, n_genes)

    # ----------------------------------------------------------
    # 2️⃣ Estimate basic properties of the raw data
    # ----------------------------------------------------------
    dropout_rate = np.mean(X_arr == 0)   # fraction of zeros
    if verbose:
        print("[magic_denoise] dropout rate =", dropout_rate)

    # ----------------------------------------------------------
    # 3️⃣ Automatic tuning (if requested)
    # ----------------------------------------------------------
    if auto_tune:
        # a) diffusion depth – give a little more smoothing for very sparse data
        t = max(2, min(8, t + int(dropout_rate * 4)))
        # b) knn – increase a bit when dropout is high
        knn = max(knn, int(0.04 * n_cells))
        # c) blend_alpha – the more drop‑outs, the more we rely on diffusion
        if blend_alpha is None:
            blend_alpha = 0.6 + 0.35 * dropout_rate   # range ≈0.6–0.95
            blend_alpha = np.clip(blend_alpha, 0.55, 0.95)
        # d) number of HVGs – 5 % of genes, capped between 500 and 2500
        if n_hvg is None:
            n_hvg = int(0.05 * n_genes)
            n_hvg = int(np.clip(n_hvg, 500, 2500))
        # e) SVD components – 8 % of genes (capped) to capture more structure
        if svd_components is None:
            svd_components = max(20, min(150, int(0.08 * n_genes)))
    else:
        # user‑specified defaults
        if blend_alpha is None:
            blend_alpha = 1.0
        if n_hvg is None:
            n_hvg = None
        if svd_components is None:
            svd_components = max(10, min(80, int(0.04 * n_genes)))

    # ----------------------------------------------------------
    # 4️⃣ √‑variance‑stabilising transform (Anscombe)
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 5️⃣ Row‑stochastic normalisation in the √‑space
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]          # rows sum to 1

    # Preserve raw library sizes for the inverse transform
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 6️⃣ HVG selection (graph construction only)
    # ----------------------------------------------------------
    hvgs = _select_hvg_seurat(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] using", hvgs.size, "highly‑variable genes for the graph")
    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 7️⃣ Build the cell‑cell graph (graphtools)
    # ----------------------------------------------------------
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix

    # ----------------------------------------------------------
    # 8️⃣ Low‑rank SVD approximation (used later for blending & adaptivity)
    # ----------------------------------------------------------
    X_lr, var_explained = _low_rank_approx(X_norm, svd_components, rnd)
    if verbose:
        print("[magic_denoise] low‑rank SVD explained variance = {:.3f}".format(var_explained))

    # ----------------------------------------------------------
    # 9️⃣ Adaptive blending weight for diffusion vs. low‑rank prior
    # ----------------------------------------------------------
    if svd_alpha is None:
        svd_alpha = _determine_svd_alpha(var_explained)
        if verbose:
            print("[magic_denoise] adaptive svd_alpha =", svd_alpha)
    else:
        if verbose:
            print("[magic_denoise] user‑provided svd_alpha =", svd_alpha)

    # ----------------------------------------------------------
    # 10️⃣ Adaptive multi‑scale diffusion weights
    # ----------------------------------------------------------
    if auto_tune:
        multi_scale_weights = _adaptive_multi_scale_weights(var_explained, multi_scale_weights)
        if verbose:
            print("[magic_denoise] adaptive multi‑scale weights =", multi_scale_weights)

    # ----------------------------------------------------------
    # 11️⃣ Multi‑scale diffusion (short + long + raw)
    # ----------------------------------------------------------
    if t > 0:
        if t_small is None:
            t_small = max(1, t // 2)
        diffused = _multi_scale_diffuse(
            data=X_norm,
            diff_op=diff_op,
            t_small=t_small,
            t_large=t,
            weights=multi_scale_weights,
            cumulative=cumulative,
        )
    else:
        diffused = X_norm.copy()

    # ----------------------------------------------------------
    # 12️⃣ Blend diffusion with low‑rank reconstruction
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 13️⃣ Blend (optional) with the raw normalised matrix
    # ----------------------------------------------------------
    blend_alpha = float(blend_alpha)   # ensure Python float
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused with raw (α = {:.3f})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 14️⃣ Inverse √‑transform & restoration of original library size
    # ----------------------------------------------------------
    # After diffusion we are still in √‑space; squaring returns count‑like values.
    data = np.square(diffused)

    if inverse_transform == 'raw':
        data = data * libsize_raw[:, None]
    else:   # 'sqrt' – classic MAGIC behaviour
        data = data * libsize_sqrt[:, None]

    # ----------------------------------------------------------
    # 15️⃣ Gene‑wise proportion scaling (keeps global gene distribution)
    # ----------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise proportion scaling")
        data = _scale_by_gene_proportions(
            denoised=data,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )
        # After gene‑wise scaling the per‑cell library sizes may have drifted.
        # Re‑scale each cell back to its original total count.
        data = _rescale_cells_to_libsize(data, libsize_raw)

    # ----------------------------------------------------------
    # 16️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink is not None and beta_shrink > 0:
        if auto_tune:
            beta_shrink, shrink_thresh = _adaptive_shrink_params(
                var_explained, beta_shrink, shrink_thresh
            )
            if verbose:
                print("[magic_denoise] adaptive shrink params: β = {:.4f}, thresh = {:.2f}".format(
                    beta_shrink, shrink_thresh))
        if verbose:
            print("[magic_denoise] applying conditional shrinkage")
        data = _shrink_small_values(data, beta=beta_shrink, thresh=shrink_thresh)

    # ----------------------------------------------------------
    # 17️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 18️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
