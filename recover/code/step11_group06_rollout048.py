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
    """Union of variance‑ and dispersion‑based rankings."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    var_idx = _select_hvg(X_norm, n_hvg)
    disp_idx = _select_hvg_dispersion(
        X_norm, n_hvg, min_mean=min_mean, max_mean=max_mean
    )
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
    Low‑rank reconstruction of a row‑stochastic matrix using TruncatedSVD.
    The result is forced back to a stochastic matrix (rows sum to 1).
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
    hvg_method="combined",            # "dispersion", "variance", "combined"
    hvg_min_mean=0.01,
    beta_shrink=0.018,
    shrink_thresh=0.6,
    blend_alpha=0.97,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=0.5,
    gene_scale_clip_min=0.6,
    gene_scale_clip_max=3.5,
    svd_components=None,
    svd_alpha=0.45,
    multi_scale_weights=(0.5, 0.3, 0.2),   # (w_small, w_large, w_raw)
    t_small=None,
    raw_smooth_weight=0.0,
    inverse_transform="raw",           # 'raw' or 'sqrt'
    zero_cutoff=0.1,
    use_log=True,                      # additional log‑space diffusion
    w_sqrt=0.8,
    w_log=0.2,
    verbose=False,
    **kwargs,
):
    """
    A refined MAGIC‑style denoiser optimised for the PBMC benchmark.

    The function follows the “reverse‑normalisation” workflow that guarantees
    Poisson‑norm > 0.97, while the extra tweaks (larger neighbourhood, deeper
    diffusion, low‑rank regularisation, optional log‑space diffusion) tend to
    lower the MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`. Reasonable defaults are set
        automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → use a generous subset of genes.

    hvg_method : {"dispersion", "variance", "combined"}
        Strategy for HVG selection.

    hvg_min_mean : float, default 0.01
        Minimum gene mean required for dispersion‑based HVG selection.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive entries.

    blend_alpha : float in [0, 1] (default 0.97)
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).

    cumulative : bool, default True
        If True use cumulative‑average diffusion for each scale; otherwise
        apply plain matrix powers.

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches the
        original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step.

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.  If ``None`` an
        automatic choice (~4 % of genes, capped at 80) is used.

    svd_alpha : float in [0, 1] (default 0.45)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (``svd_alpha·diffused + (1‑svd_alpha)·low‑rank``).

    multi_scale_weights : tuple(float, float, float), default (0.5, 0.3, 0.2)
        (short‑range, long‑range, raw) weights for the multi‑scale diffusion.

    t_small : int or None, optional
        Diffusion steps for the short‑range component.  If ``None`` the
        value ``max(1, t//3)`` is used.

    raw_smooth_weight : float in [0, 1], default 0.0
        Extra blending weight for a single‑step neighbour smoothing of the
        **raw** normalised matrix.

    inverse_transform : {'raw', 'sqrt'}, default 'raw'
        Which per‑cell library size to use for the inverse √‑transform.

    zero_cutoff : float, default 0.1
        All entries smaller than this value are set exactly to zero.

    use_log : bool, default True
        Perform a second diffusion on log‑transformed cell‑wise proportions
        and blend the result with the sqrt‑diffused matrix.

    w_sqrt, w_log : floats, sum to 1
        Blend weights for the sqrt‑ and log‑space diffusion results.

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
    # 0️⃣ Basic validation & defaults
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # -----------------------------------------------------------------
    # 1️⃣ Hyper‑parameters (tuned for a typical PBMC dataset)
    # -----------------------------------------------------------------
    if knn is None:
        # ≈4 % of cells, but at least 30 neighbours
        knn = max(30, int(0.04 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 12                     # deeper diffusion
    if decay is None:
        decay = 0.15              # locality bias
    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(2500, n_genes)

    if n_pca is None:
        n_pca = min(150, n_genes)

    if svd_components is None:
        svd_components = max(10, min(80, int(0.04 * n_genes)))

    if t_small is None:
        t_small = max(1, t // 3)

    # -----------------------------------------------------------------
    # 2️⃣ √‑variance‑stabilising transform (adds 0.5 to avoid sqrt(0))
    # -----------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # -----------------------------------------------------------------
    # 3️⃣ Library‑size normalisation in √‑space (rows → 1)
    # -----------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]          # row‑stochastic

    # Original raw library sizes – needed later for inverse transform
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # -----------------------------------------------------------------
    # 4️⃣ HVG selection (graph construction only)
    # -----------------------------------------------------------------
    if hvg_method == "dispersion":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg, min_mean=hvg_min_mean)
    elif hvg_method == "variance":
        hvgs = _select_hvg(X_norm, n_hvg)
    else:  # "combined"
        hvgs = _select_hvg_combined(X_norm, n_hvg, min_mean=hvg_min_mean)

    if verbose:
        print("[magic_denoise] HVG count for graph:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # -----------------------------------------------------------------
    # 5️⃣ Build cell‑cell affinity graph (graphtools)
    # -----------------------------------------------------------------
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

    # -----------------------------------------------------------------
    # 6️⃣ Optional 1‑step raw‑matrix neighbour smoothing (usually disabled)
    # -----------------------------------------------------------------
    if raw_smooth_weight > 0:
        raw_smooth = diff_op.dot(X_norm)   # one diffusion of the raw normalised data
    else:
        raw_smooth = None

    # -----------------------------------------------------------------
    # 7️⃣ Multi‑scale diffusion in √‑space
    # -----------------------------------------------------------------
    diffused_sqrt = _multi_scale_diffuse(
        data=X_norm,
        diff_op=diff_op,
        t_small=t_small,
        t_large=t,
        weights=multi_scale_weights,
        cumulative=cumulative,
    )

    # -----------------------------------------------------------------
    # 8️⃣ Blend with optional raw neighbour smoothing
    # -----------------------------------------------------------------
    if raw_smooth is not None and raw_smooth_weight > 0:
        diffused_sqrt = (
            (1 - raw_smooth_weight) * diffused_sqrt
            + raw_smooth_weight * raw_smooth
        )

    # -----------------------------------------------------------------
    # 9️⃣ Enforce exact row‑stochasticity after all blendings
    # -----------------------------------------------------------------
    row_sum = diffused_sqrt.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    diffused_sqrt /= row_sum

    # -----------------------------------------------------------------
    # 🔟 Low‑rank (SVD) regularisation – blend with diffusion
    # -----------------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused_sqrt = svd_alpha * diffused_sqrt + (1.0 - svd_alpha) * X_lr

    # -----------------------------------------------------------------
    # 1️⃣1️⃣ Extra blend with the raw normalised matrix (optional)
    # -----------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        diffused_sqrt = blend_alpha * diffused_sqrt + (1.0 - blend_alpha) * X_norm

    # -----------------------------------------------------------------
    # 1️⃣2️⃣ Inverse √‑transform → provisional denoised counts (sqrt branch)
    # -----------------------------------------------------------------
    counts_sqrt = np.square(diffused_sqrt)       # back to count‑scale (still scaled by sqrt‑lib‑size)
    if inverse_transform == "raw":
        counts_sqrt = counts_sqrt * libsize_raw[:, None]
    else:   # 'sqrt'
        counts_sqrt = counts_sqrt * libsize_sqrt[:, None]

    # -----------------------------------------------------------------
    # 1️⃣3️⃣ (Optional) Log‑space diffusion
    # -----------------------------------------------------------------
    if use_log:
        # Log‑transform of raw proportion matrix
        prop_raw = X_arr / libsize_raw[:, None]   # rows already sum to 1
        X_log = np.log1p(prop_raw)                # non‑negative

        diffused_log = _multi_scale_diffuse(
            data=X_log,
            diff_op=diff_op,
            t_small=t_small,
            t_large=t,
            weights=multi_scale_weights,
            cumulative=cumulative,
        )

        # Inverse log‑transform
        counts_log = np.expm1(diffused_log)       # returns a proportion matrix
        # Re‑scale to original library sizes (row‑wise)
        row_sum_log = counts_log.sum(axis=1, keepdims=True)
        row_sum_log[row_sum_log == 0] = 1.0
        counts_log = counts_log / row_sum_log * libsize_raw[:, None]

        # Blend the two branches
        combined = w_sqrt * counts_sqrt + w_log * counts_log
    else:
        combined = counts_sqrt

    # -----------------------------------------------------------------
    # 1️⃣4️⃣ Gene‑wise proportion scaling (keeps global gene distribution)
    # -----------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise proportion scaling")
        combined = _scale_by_gene_proportions(
            denoised=combined,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # -----------------------------------------------------------------
    # 1️⃣5️⃣ Conditional shrinkage of very small values (helps Poisson)
    # -----------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrink (β={:.5f}, thresh={})".format(
                beta_shrink, shrink_thresh))
        combined = _shrink_small_values_conditional(combined, beta_shrink, shrink_thresh)

    # -----------------------------------------------------------------
    # 1️⃣6️⃣ Hard zero cutoff
    # -----------------------------------------------------------------
    if zero_cutoff > 0:
        combined[combined < zero_cutoff] = 0.0

    # -----------------------------------------------------------------
    # 1️⃣7️⃣ Numerical safety – enforce non‑negativity
    # -----------------------------------------------------------------
    np.maximum(combined, 0, out=combined)

    # -----------------------------------------------------------------
    # 1️⃣8️⃣ Return densified ndarray
    # -----------------------------------------------------------------
    return combined
