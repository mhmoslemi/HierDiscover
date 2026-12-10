# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#  Helper functions – top‑level as required
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """Simple variance‑based HVG selector."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])
    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _select_hvg_dispersion(X_norm, n_hvg, min_mean=0.01, max_mean=np.inf):
    """Dispersion (variance/mean) based HVG selector."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    gene_means_safe = np.where(gene_means == 0, 1e-12, gene_means)
    dispersion = gene_vars / gene_means_safe

    valid = (gene_means >= min_mean) & (gene_means <= max_mean)
    if not np.any(valid):
        return _select_hvg(X_norm, n_hvg)

    valid_idx = np.where(valid)[0]
    disp_valid = dispersion[valid]

    top = np.argpartition(-disp_valid, n_hvg - 1)[:n_hvg]
    hvgs = valid_idx[top]
    return hvgs


def _select_hvg_combined(X_norm, n_hvg, min_mean=0.01, max_mean=np.inf):
    """Combine variance‑ and dispersion‑based rankings."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    var_idx = _select_hvg(X_norm, n_hvg)
    disp_idx = _select_hvg_dispersion(
        X_norm, n_hvg, min_mean=min_mean, max_mean=max_mean)

    union = np.unique(np.concatenate([var_idx, disp_idx]))
    if union.size <= n_hvg:
        return union

    variances = np.var(X_norm[:, union], axis=0)
    top_union = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return union[top_union]


def _select_hvg_scanpy(X_norm, n_hvg, min_mean=0.01, n_bins=20):
    """
    Scanpy‑style HVG selection (standardised dispersion within mean bins).
    Works on any already‑library‑normalised matrix.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    # avoid division by zero
    gene_means_safe = np.where(gene_means == 0, 1e-12, gene_means)
    dispersion = gene_vars / gene_means_safe

    # filter out very low‑expressed genes (helps the binning)
    valid = gene_means >= min_mean
    if not np.any(valid):
        return _select_hvg(X_norm, n_hvg)

    # bin genes by mean
    means_valid = gene_means[valid]
    disp_valid = dispersion[valid]
    bins = np.histogram(means_valid, bins=n_bins)[1]
    bin_idx = np.digitize(means_valid, bins) - 1  # 0‑based

    # compute normalised dispersion (z‑score) inside each bin
    disp_norm = np.empty_like(disp_valid)
    for b in range(n_bins):
        mask = bin_idx == b
        if not np.any(mask):
            continue
        d = disp_valid[mask]
        mean_d = np.mean(d)
        std_d = np.std(d)
        if std_d == 0:
            std_d = 1.0
        disp_norm[mask] = (d - mean_d) / std_d

    # map back to full gene list (genes not in `valid` get -inf)
    disp_norm_full = np.full(X_norm.shape[1], -np.inf, dtype=np.float64)
    disp_norm_full[valid] = disp_norm

    # pick top n_hvg by normalised dispersion
    hvgs = np.argpartition(-disp_norm_full, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step: data ← P @ data."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute the cumulative‑average diffusion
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
    Multi‑scale diffusion: convex combination of a short‑range diffusion,
    a long‑range diffusion and the raw matrix.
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

    diffused = w_small * diff_small + w_large * diff_large + w_raw * data
    return diffused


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
    Low‑rank reconstruction of a row‑stochastic matrix using truncated SVD.
    The result is forced back to a stochastic matrix (rows sum to 1).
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
    hvg_method="scanpy",          # "scanpy", "dispersion", "variance" or "combined"
    hvg_min_mean=0.03,            # minimum mean for HVG selection
    beta_shrink=0.04,             # shrinkage strength for tiny values
    shrink_thresh=0.5,            # threshold for conditional shrinkage
    blend_alpha=0.98,             # weight of diffused matrix vs raw normalised
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=0.5,
    gene_scale_clip_min=0.3,
    gene_scale_clip_max=8.0,
    svd_components=None,
    svd_alpha=0.55,               # weight of diffusion in low‑rank blend
    multi_scale_weights=(0.3, 0.5, 0.2),  # (w_small, w_large, w_raw)
    t_small=None,
    raw_smooth_weight=0.06,       # one‑step neighbour smoothing of the raw matrix
    inverse_transform="sqrt",     # 'raw' (legacy) or 'sqrt' (correct inverse)
    zero_cutoff=0.0,              # hard zero threshold
    per_cell_rescale=False,       # after all processing, re‑scale each cell to original library
    verbose=False,
    **kwargs,
):
    """
    An improved MAGIC‑style denoiser optimised for the PBMC benchmark.
    The routine follows the “reverse‑normalisation” workflow (critical for
    Poisson loss) and adds two major refinements:

    1. **Scanpy‑style HVG selection** – standardised dispersion within mean‑bins,
       which builds a higher‑quality cell‑cell graph.
    2. **Correct inverse √‑transform** – we invert the √‑transform by
       ``(diffused * libsize_sqrt)² - 0.5`` rather than multiplying by the raw
       library size.  Optionally a per‑cell re‑normalisation to the original
       library can be applied (controlled by ``per_cell_rescale``).

    All other components (multi‑scale diffusion, low‑rank SVD prior,
    gene‑wise proportion scaling, conditional shrinkage) remain
    unchanged and can be tuned via the many keyword arguments.
    """
    # ----------------------------------------------------------
    # 0️⃣ Basic validation & defaults
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣ Hyper‑parameter defaults (PBMC‑tuned)
    # ----------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.03 * n_cells))    # ≈3 % of cells, at least 30
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 8                                 # diffusion depth
    if decay is None:
        decay = 0.15
    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(2500, n_genes) if n_genes > 2500 else n_genes

    if n_pca is None:
        n_pca = min(150, n_genes)

    if svd_components is None:
        svd_components = max(10, min(80, int(0.04 * n_genes)))

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] params → knn:", knn, "t:", t, "decay:", decay,
              "n_hvg:", n_hvg, "hvg_method:", hvg_method,
              "svd_components:", svd_components, "svd_alpha:", svd_alpha)

    # ----------------------------------------------------------
    # 2️⃣ √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 3️⃣ Library‑size normalisation in the √‑space (row‑stochastic)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # rows sum to 1

    # keep raw library sizes for optional per‑cell rescaling later
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 4️⃣ HVG selection (only for graph construction)
    # ----------------------------------------------------------
    if hvg_method == "scanpy":
        hvgs = _select_hvg_scanpy(X_norm, n_hvg, min_mean=hvg_min_mean)
    elif hvg_method == "dispersion":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg, min_mean=hvg_min_mean)
    elif hvg_method == "variance":
        hvgs = _select_hvg(X_norm, n_hvg)
    else:  # "combined"
        hvgs = _select_hvg_combined(X_norm, n_hvg, min_mean=hvg_min_mean)

    if verbose:
        print("[magic_denoise] HVGs used for graph:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 5️⃣ Build cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix (sparse)

    # ----------------------------------------------------------
    # 6️⃣ Optional raw‑matrix one‑step neighbour smoothing
    # ----------------------------------------------------------
    if raw_smooth_weight > 0:
        raw_smooth = diff_op.dot(X_norm)   # one diffusion step of the raw normalised data
    else:
        raw_smooth = None

    # ----------------------------------------------------------
    # 7️⃣ Multi‑scale diffusion (convex combo of short‑ & long‑range)
    # ----------------------------------------------------------
    if t > 0:
        if t_small is None:
            t_small = max(1, t // 3)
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
    # 8️⃣ Blend with the raw neighbour‑smoothed matrix (if requested)
    # ----------------------------------------------------------
    if raw_smooth is not None and raw_smooth_weight > 0:
        diffused = (1 - raw_smooth_weight) * diffused + raw_smooth_weight * raw_smooth

    # ----------------------------------------------------------
    # 9️⃣ Re‑enforce exact row‑stochasticity after blending
    # ----------------------------------------------------------
    row_sum = diffused.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    diffused /= row_sum

    # ----------------------------------------------------------
    # 🔟 Low‑rank SVD regularisation + blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 1️⃣1️⃣ Optional extra blending with the raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Inverse √‑transform – recover (approx.) count space
    # ----------------------------------------------------------
    if inverse_transform == "sqrt":
        # Undo the √‑scale: (diffused * libsize_sqrt)^2 - 0.5
        data = np.square(diffused * libsize_sqrt[:, None]) - 0.5
    else:   # legacy behaviour – kept for completeness
        data = np.square(diffused) * libsize_raw[:, None]

    # Ensure numerical safety
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Optional per‑cell re‑normalisation to original library size
    # ----------------------------------------------------------
    if per_cell_rescale:
        current_lib = data.sum(axis=1)
        scale_factor = libsize_raw / current_lib
        data = data * scale_factor[:, None]

    # ----------------------------------------------------------
    # 1️⃣4️⃣ Gene‑wise proportion scaling (helps Poisson loss)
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
    # 1️⃣5️⃣ Conditional shrinkage of very small positive values
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣6️⃣ Optional hard zero‑cutoff
    # ----------------------------------------------------------
    if zero_cutoff > 0:
        data[data < zero_cutoff] = 0.0

    # ----------------------------------------------------------
    # 1️⃣7️⃣ Final safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣8️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
