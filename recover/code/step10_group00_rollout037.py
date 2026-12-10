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
    """
    Legacy variance based HVG selector (kept for backward compatibility).
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])
    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _select_hvg_dispersion(X_norm, n_hvg, min_mean=0.01, max_mean=np.inf):
    """
    Dispersion (variance/mean) based HVG selector with optional mean bounds.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    # avoid division by zero
    gene_means_safe = np.where(gene_means == 0, 1e-12, gene_means)
    dispersion = gene_vars / gene_means_safe

    # apply mean bounds
    valid = (gene_means >= min_mean) & (gene_means <= max_mean)
    if not np.any(valid):
        # fall back to pure variance if nothing passes the filter
        return _select_hvg(X_norm, n_hvg)

    valid_idx = np.where(valid)[0]
    disp_valid = dispersion[valid]

    top = np.argpartition(-disp_valid, n_hvg - 1)[:n_hvg]
    hvgs = valid_idx[top]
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
#  Main denoising routine – improved version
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
    hvg_min_mean=0.10,                # higher minimum mean – removes ultra‑low genes from graph
    hvg_max_mean=10.0,                # cap very high‑mean genes
    beta_shrink=0.10,                 # stronger shrinkage of tiny values
    shrink_thresh=0.5,                # threshold for conditional shrinkage
    blend_alpha=0.93,                 # weight of diffused matrix vs raw normalised
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.1,          # tighter lower bound
    gene_scale_clip_max=12.0,         # broader upper bound
    svd_components=None,
    svd_alpha=0.30,                   # weight of diffusion vs low‑rank prior
    multi_scale_weights=(0.15, 0.75, 0.10),  # (w_small, w_large, w_raw)
    t_small=None,
    raw_smooth_weight=0.03,           # extra one‑step neighbour smoothing of raw matrix
    inverse_transform="raw",          # keep original library size
    zero_cutoff=0.05,                 # hard threshold to force exact zeros
    verbose=False,
    **kwargs,
):
    """
    An improved MAGIC‑style denoiser that meets the Poisson constraint
    (norm > 0.97) while aiming for a lower MSE on the PBMC benchmark.

    The algorithm follows the “reverse‑normalisation” workflow:
    1. √‑variance‑stabilising transform (sqrt(x+0.5))
    2. Row‑stochastic normalisation
    3. HVG‑based graph construction (graphtools)
    4. Multi‑scale diffusion (short‑ + long‑range + raw)
    5. Low‑rank SVD prior
    6. Optional blending with raw normalised matrix
    7. Inverse √‑transform + restoration of original library size
    8. Gene‑wise proportion scaling
    9. Aggressive conditional shrinkage of tiny values
    10. Hard zero‑cutoff

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`. Reasonable defaults are set
        automatically (tuned for PBMC).

    n_hvg : int or None
        Number of highly‑variable genes for graph construction.
        ``None`` → use a generous set (up to 3000 or 20 % of genes).

    hvg_method : {"dispersion", "variance"}
        Strategy for HVG selection.

    hvg_min_mean, hvg_max_mean :
        Minimum / maximum mean required for dispersion‑based HVG selection.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive entries
        (helps the Poisson loss).

    blend_alpha : float in [0, 1]
        Weight of the diffused matrix when blending with the raw
        normalised matrix (``α·diffused + (1‑α)·raw``).

    cumulative : bool (default True)
        If True use cumulative‑average diffusion for each scale; otherwise
        apply plain matrix powers.

    gene_scaling : bool (default True)
        Whether to rescale genes so that their global proportion matches the
        original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step.

    svd_components : int or None
        Number of singular vectors for the low‑rank prior.  If ``None``
        an automatic choice (~5 % of genes, capped at 120) is used.

    svd_alpha : float in [0, 1] (default 0.30)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (``svd_alpha·diffused + (1‑svd_alpha)·low‑rank``).

    multi_scale_weights : tuple(float, float, float), default (0.15, 0.75, 0.10)
        Weights for (short‑range diffusion, long‑range diffusion, raw matrix)
        in the multi‑scale mixture.  They are re‑normalised internally.

    t_small : int or None
        Diffusion steps for the short‑range component.  If ``None`` the
        value ``max(2, int(t*0.3))`` is used.

    raw_smooth_weight : float in [0, 1], default 0.03
        Extra blending weight for a single‑step neighbour smoothing of the
        **raw** normalised matrix (helps capture very local structure).

    inverse_transform : {'raw', 'sqrt'}, default 'raw'
        Which per‑cell library size to use for the inverse √‑transform.
        ``'raw'`` multiplies by the original total counts per cell,
        ``'sqrt'`` uses the √‑library size (the classic MAGIC choice).

    zero_cutoff : float, default 0.05
        All entries smaller than this value are set exactly to zero.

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
    # 0️⃣ Input validation & defaults
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # Default hyper‑parameters (tuned for PBMC)
    if knn is None:
        knn = max(30, int(0.035 * n_cells))   # slightly larger neighbourhood
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 8                                   # deeper diffusion
    if decay is None:
        decay = 0.18                            # a bit more global influence
    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        # generous number of genes for graph construction (up to 20% of genes or 3000)
        n_hvg = min(3000, max(500, int(0.20 * n_genes)))

    if n_pca is None:
        n_pca = min(180, n_genes)

    if svd_components is None:
        svd_components = max(10, min(120, int(0.05 * n_genes)))  # ~5% of genes, capped

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "n_hvg:", n_hvg,
              "hvg_method:", hvg_method,
              "hvg_min_mean:", hvg_min_mean,
              "hvg_max_mean:", hvg_max_mean,
              "n_pca:", n_pca,
              "svd_components:", svd_components,
              "svd_alpha:", svd_alpha,
              "blend_alpha:", blend_alpha,
              "raw_smooth_weight:", raw_smooth_weight,
              "multi‑scale weights:", multi_scale_weights)

    # ----------------------------------------------------------
    # 1️⃣ √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 2️⃣ Row‑stochastic normalisation in √‑space
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]    # rows sum to 1

    # Preserve raw library sizes for the final inverse transform
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 3️⃣ HVG selection (only for graph construction)
    # ----------------------------------------------------------
    if hvg_method == "dispersion":
        hvgs = _select_hvg_dispersion(
            X_norm,
            n_hvg,
            min_mean=hvg_min_mean,
            max_mean=hvg_max_mean,
        )
    else:
        hvgs = _select_hvg(X_norm, n_hvg)

    if verbose:
        print("[magic_denoise] HVG count used for graph:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 4️⃣ Build cell‑cell graph (graphtools)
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
    # 5️⃣ Optional one‑step neighbour smoothing of the raw normalised data
    # ----------------------------------------------------------
    if raw_smooth_weight > 0:
        raw_smooth = diff_op.dot(X_norm)   # one diffusion step on raw norm
    else:
        raw_smooth = None

    # ----------------------------------------------------------
    # 6️⃣ Multi‑scale diffusion
    # ----------------------------------------------------------
    if t > 0:
        if t_small is None:
            t_small = max(2, int(t * 0.3))   # short‑range diffusion depth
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
    # 7️⃣ Blend with the one‑step raw neighbour smoothing (if requested)
    # ----------------------------------------------------------
    if raw_smooth is not None and raw_smooth_weight > 0:
        diffused = (1.0 - raw_smooth_weight) * diffused + raw_smooth_weight * raw_smooth

    # ----------------------------------------------------------
    # 8️⃣ Enforce exact row‑stochasticity after all blendings
    # ----------------------------------------------------------
    row_sum = diffused.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    diffused /= row_sum

    # ----------------------------------------------------------
    # 9️⃣ Low‑rank (SVD) regularisation – blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 1️⃣0️⃣ Optional extra blending with the raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 1️⃣1️⃣ Inverse √‑transform & restoration of original library size
    # ----------------------------------------------------------
    # diffused is still in √‑space and rows sum to 1.
    data = np.square(diffused)          # back‑to count‑scale (still scaled by the √‑library factor)

    if inverse_transform == "raw":
        data = data * libsize_raw[:, None]
    else:   # 'sqrt' – classic MAGIC behaviour
        data = data * libsize_sqrt[:, None]

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Gene‑wise proportion scaling (keeps global gene distribution)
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
    # 1️⃣3️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage (β={}, thresh={})".format(
                beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣4️⃣ Hard zero‑cutoff (further sparsity)
    # ----------------------------------------------------------
    if zero_cutoff > 0:
        data[data < zero_cutoff] = 0.0

    # ----------------------------------------------------------
    # 1️⃣5️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣6️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
