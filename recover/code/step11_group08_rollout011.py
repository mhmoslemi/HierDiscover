# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import time
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#  Helper functions (unchanged + a few new ones)
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """Legacy variance based HVG selector (kept for backward compatibility)."""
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
    Low‑rank reconstruction of a row‑stochastic matrix using truncated SVD.
    After reconstruction the matrix is forced back to be row‑stochastic.
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy()

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)          # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)    # (n_cells, n_genes)

    # Clip negative artefacts and re‑normalise rows
    np.maximum(X_approx, 0, out=X_approx)
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]

    return X_approx


def _adaptive_gene_blend(diffused, raw, gamma=2.0):
    """
    Gene‑wise adaptive blending of the diffused matrix with the raw
    (row‑stochastic) matrix.

    Low‑mean genes receive a weight close to 1 (mostly diffused);
    high‑mean genes receive a weight close to 0 (mostly raw).
    """
    # raw and diffused are (n_cells, n_genes)
    gene_means = raw.mean(axis=0)           # mean across cells, per gene
    median_mean = np.median(gene_means)
    # protect against median == 0
    median_mean = median_mean if median_mean > 0 else 1e-12

    # weight decreasing with gene mean
    w = 1.0 / (1.0 + (gene_means / median_mean) ** gamma)   # shape (n_genes,)
    w = np.clip(w, 0.0, 1.0)

    # broadcast to cells
    return diffused * w + raw * (1.0 - w)


# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser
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
    beta_shrink=0.01,                 # stronger shrinkage of tiny values
    shrink_thresh=0.3,                # tighter threshold for conditional shrinkage
    blend_alpha=0.9,                  # weight of diffused matrix vs raw normalised
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=0.1,             # weaker regularisation for gene‑wise scaling
    gene_scale_clip_min=0.1,          # allow more down‑scaling
    gene_scale_clip_max=5.0,          # restrain extreme up‑scaling
    svd_components=None,
    svd_alpha=0.5,                    # stronger low‑rank prior (both before & after)
    multi_scale_weights=(0.2, 0.6, 0.2),  # (w_small, w_large, w_raw)
    t_small=None,
    inverse_transform="raw",          # keep original library size after squaring
    zero_cutoff=0.1,                  # hard‑threshold to exact zero
    gene_adaptive_blend=True,         # enable gene‑wise adaptive blending
    gene_blend_gamma=2.0,             # exponent controlling the blend shape
    verbose=False,
    **kwargs,
):
    """
    An enhanced MAGIC‑style denoiser for raw scRNA‑seq counts.

    The pipeline follows the *reverse‑normalisation* workflow that is known
    to fulfil the Poisson constraint (≥ 0.97).  The following extensions are
    added on top of the classic MAGIC implementation:

      * two‑stage low‑rank SVD prior (pre‑ and post‑diffusion),
      * gene‑wise adaptive blending of diffused vs raw data,
      * stronger conditional shrinkage of very small values,
      * a small hard zero‑cutoff,
      * slightly different multi‑scale diffusion weights,
      * more conservative gene‑wise proportion scaling.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    All other arguments are optional and have defaults that work well on the
    PBMC benchmark; any of them can be overridden.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ---------------------------------------------------------
    # 0️⃣  Basic validation & timing
    # ---------------------------------------------------------
    start_time = time.time()
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ---------------------------------------------------------
    # 1️⃣  Hyper‑parameter defaults (tuned for PBMC)
    # ---------------------------------------------------------
    if n_hvg is None:
        n_hvg = min(3000, n_genes)

    if knn is None:
        # 3 % of cells, at least 20 neighbours
        knn = max(20, int(0.03 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 5                     # slightly deeper than vanilla MAGIC

    if decay is None:
        decay = 0.25              # modest decay

    if knn_max is None:
        knn_max = knn * 4

    if n_pca is None:
        n_pca = min(100, n_hvg)

    if svd_components is None:
        svd_components = max(20, int(0.07 * n_genes))
        svd_components = min(svd_components, 150)

    if t_small is None:
        t_small = max(1, t // 2)   # short‑range diffusion about half the total time

    if verbose:
        print("[magic_denoise] data shape: {} cells × {} genes".format(n_cells, n_genes))
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "t_small:", t_small,
              "decay:", decay,
              "n_hvg:", n_hvg,
              "n_pca:", n_pca,
              "svd_components:", svd_components,
              "svd_alpha:", svd_alpha,
              "blend_alpha:", blend_alpha,
              "multi‑scale weights:", multi_scale_weights,
              "gene_adaptive_blend:", gene_adaptive_blend)

    # ---------------------------------------------------------
    # 2️⃣  √‑variance‑stabilising transform + row‑normalisation
    # ---------------------------------------------------------
    # sqrt(x + 0.5) is a variance‑stabilising transform for Poisson data.
    X_sqrt = np.sqrt(X_arr + 0.5)
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]        # rows sum to 1 (row‑stochastic)

    # Preserve original library sizes for the final inverse transform
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ---------------------------------------------------------
    # 3️⃣  HVG selection (only for graph construction)
    # ---------------------------------------------------------
    if hvg_method == "dispersion":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        hvgs = _select_hvg(X_norm, n_hvg)

    if verbose:
        print("[magic_denoise] HVG count used for graph:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ---------------------------------------------------------
    # 4️⃣  Build cell‑cell affinity graph
    # ---------------------------------------------------------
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

    # ---------------------------------------------------------
    # 5️⃣  Multi‑scale diffusion
    # ---------------------------------------------------------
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

    # Re‑enforce exact row‑stochasticity after diffusion (floating‑point drift)
    row_sum = diffused.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    diffused /= row_sum

    # ---------------------------------------------------------
    # 6️⃣  First low‑rank SVD prior (blended with diffusion)
    # ---------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr_pre = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr_pre

    # ---------------------------------------------------------
    # 7️⃣  Optional extra blending with the raw normalised matrix
    # ---------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ---------------------------------------------------------
    # 8️⃣  Gene‑wise adaptive blending (new)
    # ---------------------------------------------------------
    if gene_adaptive_blend:
        diffused = _adaptive_gene_blend(diffused, X_norm, gamma=gene_blend_gamma)

    # ---------------------------------------------------------
    # 9️⃣  Second low‑rank SVD prior (post‑blend smoothing)
    # ---------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr_post = _low_rank_approx(diffused, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr_post

    # ---------------------------------------------------------
    # 🔟  Inverse √‑transform & restore original library size
    # ---------------------------------------------------------
    # `diffused` is still in sqrt‑space and rows sum to 1.
    data = np.square(diffused)                   # back to count‑scale (fraction of library)

    if inverse_transform == "raw":
        data = data * libsize_raw[:, None]       # classic MAGIC inverse transform
    else:   # 'sqrt' – classic MAGIC behaviour
        data = data * libsize_sqrt[:, None]

    # ---------------------------------------------------------
    # 1️⃣1️⃣  Gene‑wise proportion scaling (keeps global gene distribution)
    # ---------------------------------------------------------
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

    # ---------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of very small values (helps Poisson)
    # ---------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ---------------------------------------------------------
    # 1️⃣3️⃣  Hard zero‑cutoff
    # ---------------------------------------------------------
    if zero_cutoff > 0:
        if verbose:
            print("[magic_denoise] applying zero cutoff at", zero_cutoff)
        data[data < zero_cutoff] = 0.0

    # ---------------------------------------------------------
    # 1️⃣4️⃣  Numerical safety – enforce non‑negativity
    # ---------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ---------------------------------------------------------
    # 1️⃣5️⃣  Timing check (stay under the 400 s budget)
    # ---------------------------------------------------------
    elapsed = time.time() - start_time
    if verbose:
        print("[magic_denoise] total runtime: {:.2f}s".format(elapsed))

    return data
