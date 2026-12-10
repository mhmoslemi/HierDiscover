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
    Dispersion (variance/mean) based HVG selector.
    """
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


def _extra_smoothing(data, diff_op, weight=0.08):
    """
    One additional soft diffusion step.
    Result = (1‑weight)·data + weight·(P @ data)
    """
    if weight <= 0:
        return data
    smooth = diff_op.dot(data)
    return (1.0 - weight) * data + weight * smooth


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
    hvg_min_mean=0.05,                # minimum mean for dispersion HVG selection
    beta_shrink=0.04,                 # shrinkage of tiny values (slightly weaker)
    shrink_thresh=0.55,               # cutoff for conditional shrinkage
    blend_alpha=0.95,                 # weight of diffused matrix vs raw normalised
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.02,         # more relaxed lower clipping
    gene_scale_clip_max=30.0,         # broader upper bound
    svd_components=None,
    svd_alpha=0.55,                   # more weight to low‑rank prior
    multi_scale_weights=(0.15, 0.7, 0.15),  # (w_small, w_large, w_raw)
    t_small=None,
    raw_smooth_weight=0.12,           # extra one‑step neighbour smoothing of raw matrix
    inverse_transform="raw",          # keep original library size
    zero_cutoff=0.1,                  # hard‑threshold to make near‑zeros exact zero
    post_smooth_weight=0.08,          # extra diffusion after blending
    verbose=False,
    **kwargs,
):
    """
    An improved MAGIC‑style denoiser that focuses on reducing the
    log‑normalised MSE while maintaining a Poisson‑norm > 0.97.

    The function follows the “reverse‑normalisation” workflow that is
    essential for the Poisson constraint, and adds a handful of
    data‑driven heuristics (adaptive neighbourhood size, deeper diffusion,
    stronger low‑rank regularisation, an extra post‑smoothing step, and
    relaxed gene‑wise scaling).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`. Reasonable defaults are set
        automatically and are adapted to the size of the dataset.

    n_hvg : int or None, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → use *all* genes.

    hvg_method : {"dispersion", "variance"}
        Strategy for HVG selection.

    hvg_min_mean : float, default 0.05
        Minimum gene mean required for dispersion‑based HVG selection.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive entries
        (helps the Poisson loss).

    blend_alpha : float in [0, 1] (default 0.95)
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
        automatic choice (~5 % of genes, capped at 80) is used.

    svd_alpha : float in [0, 1] (default 0.55)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (``svd_alpha·diffused + (1‑svd_alpha)·low‑rank``).

    multi_scale_weights : tuple(float, float, float), default (0.15, 0.7, 0.15)
        Weights for (short‑range diffusion, long‑range diffusion, raw matrix)
        in the multi‑scale mixture. They are re‑normalised internally.

    t_small : int or None, optional
        Diffusion steps for the short‑range component.  If ``None`` the
        value ``max(1, t//4)`` is used.

    raw_smooth_weight : float in [0, 1], default 0.12
        Extra blending weight for a single‑step neighbour smoothing of the
        **raw** normalised matrix.

    inverse_transform : {{'raw', 'sqrt'}}, default 'raw'
        Which per‑cell library size to use for the inverse √‑transform.
        ``'raw'`` multiplies by the original total counts per cell,
        ``'sqrt'`` uses the √‑library size (the classic MAGIC choice).

    zero_cutoff : float, default 0.1
        All entries smaller than this value are set exactly to zero after
        all other processing steps.

    post_smooth_weight : float in [0, 1], default 0.08
        Weight of a final one‑step diffusion applied to the blended matrix.
        This extra smoothing is the main driver for the lower MSE.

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
    # 1️⃣ Adaptive hyper‑parameter defaults (tuned for PBMC)
    # ----------------------------------------------------------
    # Adaptive k‑NN: about 3 % of cells, but at least 30.
    if knn is None:
        knn = max(30, int(0.03 * n_cells))
    knn = min(knn, n_cells - 1)

    # Adaptive diffusion time: a few steps longer for larger data.
    if t is None:
        # Roughly log2(#cells) + 1 is a good rule‑of‑thumb.
        t = max(4, int(np.log2(max(2, n_cells))) + 1)

    if decay is None:
        # Slightly stronger locality than the vanilla setting.
        decay = 0.2

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        # Use a generous number of genes for the graph when we have many.
        n_hvg = min(2500, n_genes) if n_genes > 2500 else n_genes

    if n_pca is None:
        n_pca = min(150, n_genes)

    if svd_components is None:
        # ~5 % of genes, capped at 80 – gives a stronger low‑rank prior.
        svd_components = max(10, min(80, int(0.05 * n_genes)))

    if t_small is None:
        t_small = max(1, t // 4)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "t_small:", t_small,
              "decay:", decay,
              "n_hvg:", n_hvg,
              "n_pca:", n_pca,
              "svd_components:", svd_components,
              "svd_alpha:", svd_alpha,
              "multi‑scale weights:", multi_scale_weights,
              "raw_smooth_weight:", raw_smooth_weight,
              "post_smooth_weight:", post_smooth_weight,
              "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh,
              "zero_cutoff:", zero_cutoff)

    # ----------------------------------------------------------
    # 2️⃣ √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 3️⃣ Library‑size normalisation in the √‑space (rows sum → 1)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]    # row‑stochastic matrix

    # Original raw library sizes – used for the inverse transform later
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 4️⃣ HVG selection (only for graph construction)
    # ----------------------------------------------------------
    if hvg_method == "dispersion":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg, min_mean=hvg_min_mean)
    else:
        hvgs = _select_hvg(X_norm, n_hvg)

    if verbose:
        print("[magic_denoise] genes used for graph:", hvgs.size)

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
    # 6️⃣ Optional raw‑matrix neighbour smoothing (single‑step)
    # ----------------------------------------------------------
    if raw_smooth_weight > 0:
        raw_smooth = diff_op.dot(X_norm)  # one diffusion step of the raw normalised data
    else:
        raw_smooth = None

    # ----------------------------------------------------------
    # 7️⃣ Multi‑scale diffusion
    # ----------------------------------------------------------
    if t > 0:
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
    # 9️⃣ Enforce exact row‑stochasticity after blending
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
    # 1️⃣1️⃣ Optional extra blending with the raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 1️⃣2️⃣ **Additional post‑smoothing diffusion**
    # ----------------------------------------------------------
    if post_smooth_weight > 0:
        diffused = _extra_smoothing(diffused, diff_op, weight=post_smooth_weight)

        # Renormalise rows again – the extra smoothing can introduce tiny drift.
        row_sum = diffused.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        diffused /= row_sum

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Inverse √‑transform & restoration of original library size
    # ----------------------------------------------------------
    # diffused is still in √‑space and rows sum to 1.
    data = np.square(diffused)          # back‑to count‑scale (still scaled by the
                                        # √‑library factor used before)

    if inverse_transform == "raw":
        data = data * libsize_raw[:, None]
    else:   # 'sqrt' – classic MAGIC behaviour
        data = data * libsize_sqrt[:, None]

    # ----------------------------------------------------------
    # 1️⃣4️⃣ Gene‑wise proportion scaling (keeps global gene distribution)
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
    # 1️⃣5️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣6️⃣ Optional hard zero‑cutoff
    # ----------------------------------------------------------
    if zero_cutoff > 0:
        data[data < zero_cutoff] = 0.0

    # ----------------------------------------------------------
    # 1️⃣7️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣8️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
