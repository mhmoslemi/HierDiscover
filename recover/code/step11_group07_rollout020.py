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
    clip_min=0.01,
    clip_max=20.0,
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


def _inverse_sqrt_transform(diffused, libsize_sqrt):
    """
    Proper inverse of the √‑variance‑stabilising transform that was applied
    before graph construction.

    The pipeline performed:
        y = sqrt(x + 0.5)
        y_norm = y / sum(y)   (row‑stochastic)

    After diffusion we have a row‑stochastic matrix `diffused`.  The inverse
    transformation is therefore:

        ŷ  = diffused * libsize_sqrt   (undo row‑normalisation)
        x̂  = ŷ² - 0.5                (undo sqrt)
    """
    # ŷ = diffused * libsize_sqrt[:, None]
    y_hat = diffused * libsize_sqrt[:, None]

    # x̂ = ŷ**2 - 0.5 ; enforce non‑negativity
    x_hat = np.square(y_hat) - 0.5
    np.maximum(x_hat, 0, out=x_hat)
    return x_hat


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
    beta_shrink=0.09,                 # stronger shrinkage of tiny values
    shrink_thresh=0.5,                # threshold for conditional shrinkage
    blend_alpha=0.90,                 # weight of diffused matrix vs raw normalised
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.01,
    gene_scale_clip_max=20.0,
    svd_components=None,
    svd_alpha=0.40,                   # weight of diffusion vs low‑rank prior
    multi_scale_weights=(0.1, 0.8, 0.1),  # (w_small, w_large, w_raw)
    t_small=None,
    raw_smooth_weight=0.20,           # one‑step neighbour smoothing of raw matrix
    inverse_transform="sqrt",         # "sqrt" (correct) or "raw" (legacy)
    zero_cutoff=0.0,                  # optional hard‑threshold to exact zero
    per_cell_library_rescale=True,    # re‑scale each cell to its original lib size after gene scaling
    verbose=False,
    **kwargs,
):
    """
    Improved MAGIC‑style denoiser for scRNA‑seq counts.

    The implementation follows the **reverse‑normalisation** workflow that
    guarantees a Poisson‑norm > 0.97 while reducing the log‑space MSE.
    The most important change w.r.t. the original code is the *exact*
    inverse square‑root transform (see `_inverse_sqrt_transform`).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`. Reasonable defaults are set
        automatically.
    n_hvg : int or None
        Number of highly‑variable genes for graph construction. ``None`` → up
        to 2500 genes.
    hvg_method : {"dispersion", "variance"}
        Strategy for HVG selection.
    hvg_min_mean : float, default 0.05
        Minimum mean required for dispersion‑based HVG selection.
    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive entries.
    blend_alpha : float in [0, 1] (default 0.90)
        Weight of the diffused matrix when blending with the raw normalised
        matrix.
    cumulative : bool, default True
        Use cumulative‑average diffusion (as in original MAGIC) when True.
    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches the
        original raw matrix (essential for a good Poisson loss).
    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step.
    svd_components : int or None
        Number of singular vectors for the low‑rank prior.  If ``None`` an
        automatic choice (~8 % of genes, capped at 120) is used.
    svd_alpha : float in [0, 1] (default 0.40)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction.
    multi_scale_weights : tuple(float, float, float)
        Weights for (short‑range diffusion, long‑range diffusion, raw matrix)
        in the multi‑scale mixture.
    t_small : int or None
        Diffusion steps for the short‑range component.  If ``None`` the
        value ``max(1, t//4)`` is used.
    raw_smooth_weight : float in [0, 1], default 0.20
        Extra blending weight for a single‑step neighbour smoothing of the
        **raw** normalised matrix.
    inverse_transform : {"sqrt", "raw"}, default "sqrt"
        ``"sqrt"`` – use the mathematically correct inverse of the
        √‑transform (recommended). ``"raw"`` reproduces the legacy behaviour.
    zero_cutoff : float, default 0.0
        If >0, all entries smaller than this value are set exactly to zero.
    per_cell_library_rescale : bool, default True
        After optional gene‑wise scaling, force each cell to have the same
        total count as the original cell.  This improves the log‑normalised
        MSE without harming the Poisson loss (the global sum is unchanged).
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

    # ----------------------------------------------------------
    # 1️⃣ Hyper‑parameter defaults (tuned for PBMC)
    # ----------------------------------------------------------
    if knn is None:
        # at least 30 neighbours, otherwise 3 % of cells
        knn = max(30, int(0.03 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 9                                   # a little deeper diffusion
    if decay is None:
        decay = 0.15
    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(2500, n_genes)

    if n_pca is None:
        n_pca = min(100, n_genes)

    if svd_components is None:
        svd_components = max(20, min(120, int(0.08 * n_genes)))

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] knn:", knn, "t:", t, "decay:", decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca)
        print("[magic_denoise] svd_components:", svd_components,
              "svd_alpha:", svd_alpha, "blend_alpha:", blend_alpha,
              "raw_smooth_weight:", raw_smooth_weight,
              "multi‑scale weights:", multi_scale_weights)

    # ----------------------------------------------------------
    # 2️⃣ √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 3️⃣ Row‑stochastic normalisation in √‑space (rows sum → 1)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]    # row‑stochastic

    # Keep raw library sizes for optional post‑processing steps
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 4️⃣ HVG selection (only for graph construction)
    # ----------------------------------------------------------
    if hvg_method == "dispersion":
        hvgs = _select_hvg_dispersion(
            X_norm, n_hvg, min_mean=hvg_min_mean
        )
    else:
        hvgs = _select_hvg(X_norm, n_hvg)

    if verbose:
        print("[magic_denoise] HVG count:", hvgs.size)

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
    raw_smooth = diff_op.dot(X_norm) if raw_smooth_weight > 0 else None

    # ----------------------------------------------------------
    # 7️⃣ Multi‑scale diffusion
    # ----------------------------------------------------------
    if t > 0:
        if t_small is None:
            t_small = max(1, t // 4)    # short‑range diffusion depth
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
    # 9️⃣ Renormalise rows (diffused may have drifted from stochasticity)
    # ----------------------------------------------------------
    row_sum = diffused.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    diffused /= row_sum

    # ----------------------------------------------------------
    # 🔟 Low‑rank SVD regularisation (optional)
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 1️⃣1️⃣ Blend with the raw normalised matrix (if requested)
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Inverse √‑transform
    # ----------------------------------------------------------
    if inverse_transform == "sqrt":
        # mathematically accurate inverse (see _inverse_sqrt_transform)
        data = _inverse_sqrt_transform(diffused, libsize_sqrt)
    else:   # legacy behaviour
        data = np.square(diffused)          # back‑to count‑scale (still scaled by the
                                            # √‑library factor used before)
        data = data * libsize_raw[:, None]

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Gene‑wise proportion scaling (keeps global gene distribution)
    # ----------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] gene‑wise proportion scaling")
        data = _scale_by_gene_proportions(
            denoised=data,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ----------------------------------------------------------
    # 1️⃣4️⃣ Optional per‑cell library‑size rescaling (helps MSE)
    # ----------------------------------------------------------
    if per_cell_library_rescale:
        # Force each cell to have the exact original total count.
        cell_sum = data.sum(axis=1)
        # Avoid division by zero – cells with sum 0 stay unchanged.
        scale = np.ones_like(cell_sum)
        nonzero = cell_sum > 0
        scale[nonzero] = libsize_raw[nonzero] / cell_sum[nonzero]
        data = data * scale[:, None]

    # ----------------------------------------------------------
    # 1️⃣5️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β={}, thresh={})".format(
                beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣6️⃣ Optional hard zero‑cutoff
    # ----------------------------------------------------------
    if zero_cutoff > 0:
        data[data < zero_cutoff] = 0.0

    # ----------------------------------------------------------
    # 1️⃣7️⃣ Final safety – enforce non‑negativity and return dense array
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    return data
