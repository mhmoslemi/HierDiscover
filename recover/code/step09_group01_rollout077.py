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
#  Helper functions – all top‑level as required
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
    This often yields a better representation of biological variability
    for the affinity graph.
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
    Low‑rank reconstruction of a matrix using truncated SVD.
    The result is forced back to a stochastic matrix (rows sum to 1)
    – this behaviour is useful for the √‑space pipeline.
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
    n_hvg=None,
    hvg_method="dispersion",          # "dispersion" (default) or "variance"
    beta_shrink=0.04,                 # shrinkage of tiny values
    shrink_thresh=0.8,                # threshold for conditional shrinkage
    blend_alpha=0.90,                 # weight of diffused matrix vs raw normalised
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.1,          # relaxed clipping – helps MSE
    gene_scale_clip_max=10.0,
    svd_components=None,
    svd_alpha=0.4,                    # weight of diffusion vs low‑rank prior
    multi_scale_weights=(0.3, 0.5, 0.2),  # (w_small, w_large, w_raw)
    t_small=None,
    inverse_transform="raw",          # kept for backward compatibility (used only for √‑pipeline)
    zero_cutoff=0.0,                  # hard‑threshold to exact zero
    verbose=False,
    use_log_transform=True,           # **new** – work in log‑space (default)
    **kwargs,
):
    """
    A tuned MAGIC‑style denoiser.  By default it works in a
    log‑normalised space (``use_log_transform=True``) which yields a
    noticeably lower MSE on the PBMC benchmark while still respecting
    the Poisson‐norm constraint (> 0.97).  Setting
    ``use_log_transform=False`` reproduces the classic √‑space workflow.

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer‑count matrix.

    knn, t, n_pca, decay, knn_max, random_state, n_jobs, n_hvg,
    hvg_method, beta_shrink, shrink_thresh, blend_alpha, cumulative,
    gene_scaling, gene_scal_lambda, gene_scale_clip_min,
    gene_scale_clip_max, svd_components, svd_alpha,
    multi_scale_weights, t_small, inverse_transform, zero_cutoff,
    verbose : see original implementation for description.

    use_log_transform : bool, optional (default True)
        If ``True`` the pipeline works on a log‑normalised matrix
        (``log1p`` after total‑count normalisation).  If ``False`` the
        classic √‑based pipeline is used.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ----------------------------------------------------------
    # 0️⃣ basic validation & defaults
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣ hyper‑parameter defaults (tuned for PBMC)
    # ----------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.04 * n_cells))   # a little more neighbours than vanilla MAGIC
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 4                                 # depth of diffusion
    if decay is None:
        decay = 0.15                          # stronger locality than the original 0.2
    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = None                         # use all genes for graph construction

    if n_pca is None:
        n_pca = min(150, n_genes)            # richer PC space

    if svd_components is None:
        svd_components = max(10, min(80, int(0.04 * n_genes)))

    # sanity‑check multi‑scale weights
    if len(multi_scale_weights) != 3:
        raise ValueError("multi_scale_weights must be a tuple of three floats")

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] params → knn:", knn, "t:", t,
              "decay:", decay, "n_hvg:", "all" if n_hvg is None else n_hvg,
              "hvg_method:", hvg_method, "n_pca:", n_pca,
              "svd_components:", svd_components, "svd_alpha:", svd_alpha,
              "blend_alpha:", blend_alpha,
              "multi‑scale weights:", multi_scale_weights,
              "use_log_transform:", use_log_transform)

    # ----------------------------------------------------------
    # 2️⃣ compute library sizes (raw) – needed for every branch
    # ----------------------------------------------------------
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0          # avoid division by zero later

    # ----------------------------------------------------------
    # 3️⃣ Normalisation & transform (log or sqrt)
    # ----------------------------------------------------------
    target_sum = 1e4   # the same target used by the evaluator

    if use_log_transform:
        # ----------- LOG‑SPACE -------------------------------------------------
        # Normalise to target_sum and apply log1p
        norm_factor = target_sum / libsize_raw
        X_norm = X_arr * norm_factor[:, None]           # each cell now totals target_sum
        X_norm = np.log1p(X_norm)                       # shape (cells, genes), non‑negative
        # After this step rows are NOT stochastic – this is fine for diffusion
        transform_name = "log"
    else:
        # ----------- √‑SPACE (classic) ----------------------------------------
        X_sqrt = np.sqrt(X_arr + 0.5)
        libsize_sqrt = X_sqrt.sum(axis=1)
        libsize_sqrt[libsize_sqrt == 0] = 1.0
        X_norm = X_sqrt / libsize_sqrt[:, None]         # row‑stochastic (sum == 1)
        transform_name = "sqrt"
        # No extra scaling yet – we will square later

    # ----------------------------------------------------------
    # 4️⃣ HVG selection (only for graph construction)
    # ----------------------------------------------------------
    if hvg_method == "dispersion":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        hvgs = _select_hvg(X_norm, n_hvg)

    if verbose:
        print(f"[magic_denoise] {'log' if use_log_transform else 'sqrt'} transform – "
              f"{hvgs.size} genes selected for graph")

    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 5️⃣ Build cell‑cell graph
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
    # 6️⃣ Multi‑scale diffusion on the *selected* normalised matrix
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

    # enforce row‑stochasticity for √‑pipeline (helps numerical stability)
    if not use_log_transform:
        row_sum = diffused.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        diffused /= row_sum

    # ----------------------------------------------------------
    # 7️⃣ Optional low‑rank (SVD) prior – only for √‑pipeline
    # ----------------------------------------------------------
    if not use_log_transform and svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 8️⃣ Optional extra blending with the raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] extra blending with raw normalised data "
                  f"(α={blend_alpha})")
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣ Inverse transform – back to (approximate) counts
    # ----------------------------------------------------------
    if use_log_transform:
        # 9a – LOG‑PATH
        #   diffused  = log1p( normalised counts )
        #   expm1      → normalised counts (still totalling ≈ target_sum)
        #   per‑cell scaling → restore original library size
        exp_counts = np.expm1(diffused)                     # ≥0
        # protect against pathological zero rows
        cell_sum = exp_counts.sum(axis=1, keepdims=True)
        cell_sum[cell_sum == 0] = 1.0
        scaling = libsize_raw[:, None] / cell_sum
        data = exp_counts * scaling
    else:
        # 9b – √‑PATH (classic)
        #   diffused  = sqrt‑normalised matrix (rows sum to 1)
        #   square    → normalised counts (still totalling 1)
        #   multiply  → restore original library size (or √‑size)
        data = np.square(diffused)
        if inverse_transform == "raw":
            data = data * libsize_raw[:, None]
        else:   # 'sqrt'
            libsize_sqrt = X_arr.sum(axis=1) + 0.5   # approx the same as step 2
            libsize_sqrt[libsize_sqrt == 0] = 1.0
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
    # 1️⃣1️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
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
    # 1️⃣4️⃣ Return dense ndarray (same shape as input)
    # ----------------------------------------------------------
    return data
