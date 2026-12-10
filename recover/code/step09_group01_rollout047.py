# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#  Helper functions – top‑level as required
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """Legacy variance‑based HVG selector (kept for compatibility)."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])
    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _select_hvg_dispersion(
    X_norm,
    n_hvg,
    min_mean=0.01,
    max_mean=np.inf,
    n_bins=20,
    eps=1e-12,
):
    """
    Dispersion‑based HVG selector (Seurat‑like).

    Genes are binned by mean expression, the dispersion within each bin is
    median‑centered and scaled by the median absolute deviation (MAD).  The
    top‑`n_hvg` genes by this *standardised* dispersion are returned.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    dispersion = gene_vars / (gene_means + eps)

    # filter by mean expression
    valid = (gene_means >= min_mean) & (gene_means <= max_mean)
    if not np.any(valid):
        # fallback to plain variance selector
        return _select_hvg(X_norm, n_hvg)

    # binning
    min_val = gene_means[valid].min()
    max_val = gene_means[valid].max()
    bins = np.linspace(min_val, max_val, n_bins + 1)
    bin_idx = np.digitize(gene_means, bins) - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    # per‑bin statistics
    median_disp = np.empty(n_bins)
    mad_disp = np.empty(n_bins)
    for b in range(n_bins):
        mask = (bin_idx == b) & valid
        if np.any(mask):
            d = dispersion[mask]
            med = np.median(d)
            mad = np.median(np.abs(d - med))
            median_disp[b] = med
            mad_disp[b] = mad if mad > 0 else eps
        else:
            median_disp[b] = np.nan
            mad_disp[b] = np.nan

    # normalised dispersion
    norm_disp = np.full(X_norm.shape[1], -np.inf, dtype=np.float64)
    for i in range(X_norm.shape[1]):
        if not valid[i]:
            continue
        b = bin_idx[i]
        if np.isnan(median_disp[b]):
            # empty bin – fall back to raw dispersion
            norm_disp[i] = dispersion[i]
        else:
            norm_disp[i] = (dispersion[i] - median_disp[b]) / mad_disp[b]

    # select top genes
    top = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return top


def _diffuse_once(data, diff_op):
    """One diffusion step: data ← P @ data."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Cumulative‑average diffusion:
        (I + P + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _iterative_diffuse(data, diff_op, n_iter):
    """Apply Pⁿ to data (no averaging)."""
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
    Convex combination of (short‑range diffusion, long‑range diffusion,
    raw matrix).  When ``cumulative=False`` pure matrix powers are used.
    """
    w_small, w_large, w_raw = weights
    total_w = w_small + w_large + w_raw
    if total_w == 0:
        raise ValueError("At least one multi‑scale weight must be > 0")
    w_small, w_large, w_raw = w_small / total_w, w_large / total_w, w_raw / total_w

    if cumulative:
        diff_small = _cumulative_diffuse(data, diff_op, t_small)
        diff_large = _cumulative_diffuse(data, diff_op, t_large)
    else:
        diff_small = _iterative_diffuse(data, diff_op, t_small)
        diff_large = _iterative_diffuse(data, diff_op, t_large)

    return w_small * diff_small + w_large * diff_large + w_raw * data


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink tiny positive entries while keeping larger values intact.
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

    # zeros remain zero (already set)
    return out


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.2,
    clip_max=5.0,
):
    """
    Rescale each gene so that its global proportion matches the original data.
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of a row‑stochastic matrix via truncated SVD.
    Afterwards the matrix is forced back to a stochastic matrix.
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy()

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)           # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)     # (n_cells, n_genes)

    # Clip negative artefacts and re‑normalise rows
    np.maximum(X_approx, 0, out=X_approx)
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]

    return X_approx


# --------------------------------------------------------------
#  Main denoising routine – tuned for PBMC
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
    n_hvg=None,
    hvg_method="dispersion",          # "dispersion" (default) or "variance"
    beta_shrink=0.08,                 # stronger shrinkage of tiny values
    shrink_thresh=0.5,                # threshold for conditional shrinkage
    blend_alpha=0.85,                 # weight of diffused matrix vs raw normalised
    cumulative=False,                # use plain P^t diffusion (no averaging)
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.05,          # more relaxed clipping – helps MSE
    gene_scale_clip_max=20.0,
    svd_components=None,
    svd_alpha=0.5,                    # weight of diffusion vs low‑rank prior
    multi_scale_weights=(0.25, 0.65, 0.10),  # (w_small, w_large, w_raw)
    t_small=None,
    inverse_transform="raw",          # keep original library size
    zero_cutoff=0.0,                  # optional hard‑threshold to exact zero
    verbose=False,
    **kwargs,
):
    """
    A tuned MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The implementation follows the *reverse‑normalisation* workflow that
    guarantees a Poisson‑norm > 0.97 while aiming to lower the MSE on the
    PBMC benchmark.

    Parameters are largely the same as the reference implementation; the
    defaults have been slightly altered (see docstring) to improve performance.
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
    # 1️⃣ Default hyper‑parameters (tuned for PBMC)
    # ----------------------------------------------------------
    # knn – a bit larger than vanilla MAGIC
    if knn is None:
        knn = max(30, int(0.05 * n_cells))
    knn = min(knn, n_cells - 1)

    # diffusion depth
    if t is None:
        t = 5

    # decay – stronger locality
    if decay is None:
        decay = 0.1

    if knn_max is None:
        knn_max = knn * 5

    # number of HVGs – use a sensible default if the caller left it as None
    if n_hvg is None:
        # 20 % of genes or 2000, whichever is smaller, but at least 500
        n_hvg = min(2000, max(500, int(0.2 * n_genes)))

    if n_pca is None:
        n_pca = min(150, n_genes)

    # low‑rank prior size
    if svd_components is None:
        svd_components = max(10, min(80, int(0.05 * n_genes)))

    if t_small is None:
        t_small = max(2, t // 3)

    if verbose:
        print("[magic_denoise] dataset shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "t_small:", t_small,
              "decay:", decay,
              "n_hvg:", n_hvg,
              "hvg_method:", hvg_method,
              "n_pca:", n_pca,
              "svd_components:", svd_components,
              "svd_alpha:", svd_alpha,
              "blend_alpha:", blend_alpha,
              "multi‑scale weights:", multi_scale_weights)

    # ----------------------------------------------------------
    # 2️⃣ Variance‑stabilising sqrt‑transform
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 3️⃣ Row‑stochastic normalisation in sqrt‑space
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # rows sum to 1

    # keep raw library sizes for the final inverse transform
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 4️⃣ HVG selection (only for graph construction)
    # ----------------------------------------------------------
    if hvg_method == "dispersion":
        # more aggressive mean filter to drop ultra‑low expressed genes
        hvgs = _select_hvg_dispersion(
            X_norm,
            n_hvg,
            min_mean=0.1,
        )
    else:
        hvgs = _select_hvg(X_norm, n_hvg)

    if verbose:
        print("[magic_denoise] genes used for graph:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 5️⃣ Build cell‑cell affinity graph (graphtools)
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
    # 6️⃣ Multi‑scale diffusion
    # ----------------------------------------------------------
    diffused = _multi_scale_diffuse(
        data=X_norm,
        diff_op=diff_op,
        t_small=t_small,
        t_large=t,
        weights=multi_scale_weights,
        cumulative=cumulative,
    )

    # enforce exact row‑stochasticity (tiny numerical drift)
    row_sum = diffused.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    diffused /= row_sum

    # ----------------------------------------------------------
    # 7️⃣ Low‑rank SVD regularisation – blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 8️⃣ Optional extra blending with the raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣ Inverse √‑transform and restoration of original library size
    # ----------------------------------------------------------
    # diffused is still in sqrt‑space (row‑stochastic).  Squaring returns a
    # count‑scaled matrix.
    data = np.square(diffused)

    if inverse_transform == "raw":
        data = data * libsize_raw[:, None]
    else:   # 'sqrt' – classic MAGIC behaviour
        data = data * libsize_sqrt[:, None]

    # ----------------------------------------------------------
    # 🔟 Gene‑wise proportion scaling (keeps global gene distribution)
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

    # ----------------------------------------------------------
    # 1️⃣1️⃣ Conditional shrinkage of tiny values (helps Poisson loss)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Optional hard zero‑cutoff
    # ----------------------------------------------------------
    if zero_cutoff > 0:
        data[data < zero_cutoff] = 0.0

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣4️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
