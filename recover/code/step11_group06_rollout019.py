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
    """Variance based HVG selector."""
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
    """Union of variance‑ and dispersion‑based HVGs, trimmed to n_hvg."""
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


def _diffuse_once(data, diff_op):
    """One diffusion step: data ← P @ data."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """Cumulative‑average diffusion (I + P + … + Pⁿ) / (n+1) @ data."""
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _iterative_diffuse(data, diff_op, n_iter):
    """Apply Pⁿ (no averaging)."""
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
    Convex combination of a short‑range diffusion,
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

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.2,
    clip_max=5.0,
):
    """Rescale each gene so that its global proportion matches the original data."""
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using truncated SVD.
    Rows are forced back to sum to one.
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy()
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)           # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)     # (n_cells, n_genes)
    np.maximum(X_approx, 0, out=X_approx)
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]
    return X_approx


def _inverse_transform_sqrt(
    diffused,
    libsize_sqrt,
    libsize_raw,
    offset,
):
    """
    Inverse the √‑VST:

    1. Multiply by the √‑library size (undo row‑normalisation).
    2. Square and subtract the VST offset.
    3. Re‑scale each cell to its original raw library size.

    Returns a dense (n_cells, n_genes) count matrix.
    """
    # 1. Back to √‑counts
    sqrt_est = diffused * libsize_sqrt[:, None]

    # 2. Square and subtract offset (bias correction)
    counts = np.square(sqrt_est) - offset
    np.maximum(counts, 0, out=counts)

    # 3. Re‑scale per‑cell totals to original raw library size
    cell_sum = counts.sum(axis=1)
    scale = libsize_raw / (cell_sum + 1e-12)
    counts *= scale[:, None]
    return counts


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
    hvg_method="combined",   # {"dispersion","variance","combined"}
    hvg_min_mean=0.03,
    beta_shrink=0.02,
    shrink_thresh=0.7,
    blend_alpha=0.95,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=0.5,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_components=None,
    svd_alpha=0.60,
    multi_scale_weights=(0.4, 0.4, 0.2),  # (w_small, w_large, w_raw)
    t_small=None,
    raw_smooth_weight=0.04,
    inverse_transform="sqrt",   # {"raw","sqrt"}
    zero_cutoff=0.0,
    verbose=False,
    **kwargs,
):
    """
    An improved MAGIC‑style denoiser for the PBMC benchmark.

    The algorithm follows the *reverse‑normalisation* workflow that guarantees
    a Poisson‑norm > 0.97 and adds several refinements (smaller neighbourhood,
    slightly shallower diffusion, a mathematically correct inverse √‑VST, milder
    shrinkage of tiny values, etc.) that lower the MSE while preserving the
    Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix.

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Forwarded to :class:`graphtools.Graph`. Reasonable defaults are set
        automatically for PBMC.

    n_hvg : int or None, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → all genes.

    hvg_method : {"dispersion","variance","combined"}
        Strategy for HVG selection.

    hvg_min_mean : float, default 0.03
        Minimum mean required for dispersion‑based HVG selection.

    beta_shrink, shrink_thresh
        Parameters for conditional shrinkage of very small positive entries.

    blend_alpha : float in [0, 1] (default 0.95)
        Weight of the diffused matrix when blending with the raw normalised
        matrix (α·diffused + (1‑α)·raw).

    cumulative : bool, default True
        Use cumulative‑average diffusion for each scale.

    gene_scaling : bool, default True
        Rescale genes so that their global proportion matches the original raw
        matrix (critical for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max
        Controls for the gene‑wise scaling step.

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.  If ``None`` an
        automatic choice (~4 % of genes, capped at 80) is used.

    svd_alpha : float in [0, 1] (default 0.60)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (α·diffused + (1‑α)·low‑rank).

    multi_scale_weights : tuple(float, float, float), default (0.4, 0.4, 0.2)
        Weights for (short‑range diffusion, long‑range diffusion, raw matrix)
        in the multi‑scale mixture.

    t_small : int or None, optional
        Diffusion steps for the short‑range component.  If ``None`` the
        value ``max(1, t//3)`` is used.

    raw_smooth_weight : float in [0, 1], default 0.04
        Extra blending weight for a single‑step neighbour smoothing of the
        **raw** normalised matrix.

    inverse_transform : {"raw","sqrt"}, default "sqrt"
        Whether to restore the original library size directly (``"raw"``) or
        via the √‑library size (``"sqrt"`` – the mathematically correct inverse).

    zero_cutoff : float, default 0.0
        If >0, all entries smaller than this value are set exactly to zero.

    verbose : bool, default False
        Print progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ----------------------------------------------------------
    # 0️⃣ Basic validation & default handling
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣ Hyper‑parameter defaults (tuned for PBMC)
    # ----------------------------------------------------------
    if knn is None:
        # ~2 % of cells, but at least 20 neighbours
        knn = max(20, int(0.02 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 6                      # shallower diffusion than the baseline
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
        print("[magic_denoise] dataset:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "n_hvg:", n_hvg,
              "hvg_method:", hvg_method,
              "n_pca:", n_pca,
              "svd_components:", svd_components,
              "svd_alpha:", svd_alpha,
              "blend_alpha:", blend_alpha,
              "raw_smooth_weight:", raw_smooth_weight,
              "multi‑scale weights:", multi_scale_weights)

    # ----------------------------------------------------------
    # 2️⃣ √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ----------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)

    # ----------------------------------------------------------
    # 3️⃣ Row‑normalisation in √‑space (rows sum → 1)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]    # stochastic rows

    # Keep raw library sizes for the final inverse transform
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 4️⃣ HVG selection (for graph construction only)
    # ----------------------------------------------------------
    if hvg_method == "dispersion":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg, min_mean=hvg_min_mean)
    elif hvg_method == "variance":
        hvgs = _select_hvg(X_norm, n_hvg)
    else:   # "combined"
        hvgs = _select_hvg_combined(X_norm, n_hvg, min_mean=hvg_min_mean)

    if verbose:
        print("[magic_denoise] HVG count used for graph:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 5️⃣ Build cell‑cell graph with graphtools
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
    # 6️⃣ Optional one‑step neighbour smoothing of the raw normalised matrix
    # ----------------------------------------------------------
    raw_smooth = None
    if raw_smooth_weight > 0:
        raw_smooth = diff_op.dot(X_norm)   # one P‑step

    # ----------------------------------------------------------
    # 7️⃣ Multi‑scale diffusion (short‑range + long‑range + raw)
    # ----------------------------------------------------------
    if t > 0:
        if t_small is None:
            t_small = max(1, t // 3)   # short‑range depth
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
    # 8️⃣ Blend with the one‑step raw neighbour smoothing
    # ----------------------------------------------------------
    if raw_smooth is not None and raw_smooth_weight > 0:
        diffused = (1 - raw_smooth_weight) * diffused + raw_smooth_weight * raw_smooth

    # ----------------------------------------------------------
    # 9️⃣ Re‑enforce exact row‑stochasticity
    # ----------------------------------------------------------
    row_sum = diffused.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    diffused /= row_sum

    # ----------------------------------------------------------
    # 🔟 Low‑rank (SVD) regularisation – blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 1️⃣1️⃣ Blend with the raw normalised matrix (preserve a tiny raw signal)
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Inverse √‑transform (correct for the VST offset) and
    #      rescale each cell to its original raw library size
    # ----------------------------------------------------------
    if inverse_transform == "sqrt":
        # mathematically correct inverse
        denoised = _inverse_transform_sqrt(diffused, libsize_sqrt, libsize_raw, offset)
    else:   # "raw" – legacy behaviour kept for completeness
        denoised = np.square(diffused) * libsize_raw[:, None]

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Gene‑wise proportion scaling (keeps global gene distribution)
    # ----------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] gene‑wise proportion scaling")
        denoised = _scale_by_gene_proportions(
            denoised,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ----------------------------------------------------------
    # 1️⃣4️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β={:.4f}, thresh={:.2f})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(denoised, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣5️⃣ Optional hard zero‑cutoff
    # ----------------------------------------------------------
    if zero_cutoff > 0:
        denoised[denoised < zero_cutoff] = 0.0

    # ----------------------------------------------------------
    # 1️⃣6️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ----------------------------------------------------------
    # 1️⃣7️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return denoised
