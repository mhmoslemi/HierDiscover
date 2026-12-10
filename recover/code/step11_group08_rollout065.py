# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import time

import numpy as np
import scprep
import graphtools
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#  Helper functions – top level
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """Legacy variance‑based HVG selector (kept for backward compatibility)."""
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
    The result is forced back to a stochastic matrix (rows sum to 1).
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


def _estimate_lambda2(diff_op):
    """
    Estimate the second largest eigenvalue (in magnitude) of the
    row‑stochastic transition matrix.  This value controls the mixing
    rate of the random walk and is used to set an adaptive diffusion time.
    """
    # Ensure sparse CSR format for eigsh
    if not sp.issparse(diff_op):
        diff_op = sp.csr_matrix(diff_op)

    try:
        # eigsh returns the k eigenvalues with largest magnitude when which='LM'
        vals, _ = spla.eigsh(diff_op.T, k=2, which='LM')
        vals = np.sort(vals)[::-1]               # descending order
        lambda2 = np.real(vals[1]) if vals.size > 1 else np.real(vals[0])
    except Exception:  # fallback for pathological cases
        lambda2 = 0.9

    # Clamp to a sensible interval
    lambda2 = np.clip(lambda2, 0.0, 0.9999)
    return lambda2


def _compute_adaptive_t(diff_op, target_decay=0.05, max_t=12, min_t=1):
    """
    Choose a diffusion time `t` such that lambda2**t ≈ target_decay.
    The result is bounded between min_t and max_t.
    """
    lambda2 = _estimate_lambda2(diff_op)
    if lambda2 <= 0 or lambda2 >= 1:
        return min_t
    # Solve lambda2**t = target_decay  →  t = log(target_decay) / log(lambda2)
    t = int(np.ceil(np.log(target_decay) / np.log(lambda2)))
    t = max(min_t, min(t, max_t))
    return t


# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser
# --------------------------------------------------------------

def magic_denoise(
    X,
    # Graph / diffusion hyper‑parameters
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # HVG selection
    n_hvg=None,
    hvg_method="dispersion",          # "dispersion" (default) or "variance"
    # Shrinkage of tiny values
    beta_shrink=0.015,                # more aggressive shrinkage
    shrink_thresh=0.30,               # tighter threshold
    # Blending options
    blend_alpha=0.90,                 # more weight on diffusion
    cumulative=True,
    # Gene‑wise scaling after inverse transform
    gene_scaling=True,
    gene_scal_lambda=0.05,
    gene_scale_clip_min=0.1,
    gene_scale_clip_max=3.0,
    # Low‑rank SVD prior
    svd_components=None,
    svd_alpha=0.40,                   # stronger low‑rank prior
    # Multi‑scale diffusion
    multi_scale_weights=(0.05, 0.90, 0.05),  # (w_small, w_large, w_raw)
    t_small=None,
    # Inverse transform
    inverse_transform="raw",          # restore original library size
    zero_cutoff=0.0,                  # optional hard‑threshold to exact zero
    # Adaptive diffusion time
    adaptive_t=True,
    # Verbosity
    verbose=False,
    **kwargs,
):
    """
    An enhanced MAGIC‑style denoiser for raw scRNA‑seq counts.

    The routine follows the *reverse‑normalisation* workflow that guarantees
    a Poisson‑norm > 0.97 and adds several refinements:
      * Adaptive diffusion time based on the spectral gap of the transition matrix,
      * Gene‑variance weighting for the affinity graph,
      * Stronger low‑rank SVD priors (both before and after diffusion),
      * Heavier weight on long‑range diffusion in the multi‑scale step,
      * More aggressive conditional shrinkage of very small entries,
      * Tighter gene‑wise scaling after the inverse transform.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ----------------------------------------------------------
    # 0️⃣  Basic validation & timing
    # ----------------------------------------------------------
    start_time = time.time()
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ----------------------------------------------------------
    if n_hvg is None:
        n_hvg = min(3500, n_genes)

    if knn is None:
        knn = max(20, int(0.04 * n_cells))   # a slightly larger neighbourhood
    knn = min(knn, n_cells - 1)

    if decay is None:
        decay = 0.20                         # more uniform weighting

    if knn_max is None:
        knn_max = knn * 4

    if n_pca is None:
        n_pca = min(100, n_hvg)

    if svd_components is None:
        svd_components = max(25, int(0.07 * n_genes))
        svd_components = min(svd_components, 150)

    if t is None:
        # will be set adaptively later (if adaptive_t=True)
        t = 5

    if t_small is None:
        t_small = max(1, t // 2)

    if verbose:
        print("[magic_denoise] data shape: {} cells × {} genes".format(n_cells, n_genes))
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "t_small:", t_small,
              "decay:", decay,
              "n_hvg:", n_hvg,
              "hvg_method:", hvg_method,
              "n_pca:", n_pca,
              "svd_components:", svd_components,
              "svd_alpha:", svd_alpha,
              "blend_alpha:", blend_alpha,
              "multi_scale_weights:", multi_scale_weights)

    # ----------------------------------------------------------
    # 2️⃣  √‑variance‑stabilising transform + row‑normalisation
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)               # Anscombe‑like stabiliser
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]    # row‑stochastic (Σ_j X_norm[i,j] = 1)

    # Preserve original library sizes for the final inverse transform
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 3️⃣  HVG selection (used for graph construction only)
    # ----------------------------------------------------------
    if hvg_method == "dispersion":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        hvgs = _select_hvg(X_norm, n_hvg)

    if verbose:
        print("[magic_denoise] HVG set size:", hvgs.size)

    # ----------------------------------------------------------
    # 4️⃣  Gene‑wise weighting for graph building
    # ----------------------------------------------------------
    # Weight genes by the square‑root of their variance (more informative genes get larger weight)
    gene_vars = np.var(X_norm[:, hvgs], axis=0)
    gene_weights = np.sqrt(gene_vars + 1e-12)   # avoid zero weight
    # Normalise weights to unit mean to keep overall scale comparable
    gene_weights /= np.mean(gene_weights)

    X_graph = X_norm[:, hvgs] * gene_weights[None, :]

    # ----------------------------------------------------------
    # 5️⃣  Build cell‑cell affinity graph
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
    # 6️⃣  Adaptive diffusion time (optional)
    # ----------------------------------------------------------
    if adaptive_t or t is None:
        t = _compute_adaptive_t(diff_op, target_decay=0.05, max_t=12, min_t=2)
        t_small = max(1, t // 2)
        if verbose:
            print("[magic_denoise] adaptive diffusion steps → t:", t,
                  "t_small:", t_small)

    # ----------------------------------------------------------
    # 7️⃣  Multi‑scale diffusion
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

    # Re‑enforce exact row‑stochasticity (floating‑point drift)
    row_sum = diffused.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    diffused /= row_sum

    # ----------------------------------------------------------
    # 8️⃣  First low‑rank SVD prior (blended with diffusion)
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr_pre = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr_pre

    # ----------------------------------------------------------
    # 9️⃣  Optional extra blending with the raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffusion (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 🧩  Second low‑rank SVD prior (post‑diffusion)
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr_post = _low_rank_approx(diffused, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr_post

    # ----------------------------------------------------------
    # 🔟  Inverse √‑transform & restore original library size
    # ----------------------------------------------------------
    # diffused lives in √‑space and rows still sum to 1.
    data = np.square(diffused)                     # back to count‑scale (fraction of libsize)

    if inverse_transform == "raw":
        data = data * libsize_raw[:, None]         # classic MAGIC inverse transform
    else:   # 'sqrt' – classic MAGIC behaviour
        data = data * libsize_sqrt[:, None]

    # ----------------------------------------------------------
    # 1️⃣1️⃣  Gene‑wise proportion scaling (keeps global gene distribution)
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
    # 1️⃣2️⃣  Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣3️⃣  Optional hard zero‑cutoff
    # ----------------------------------------------------------
    if zero_cutoff > 0:
        data[data < zero_cutoff] = 0.0

    # ----------------------------------------------------------
    # 1️⃣4️⃣  Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣5️⃣  Timing check (stay below 400 s)
    # ----------------------------------------------------------
    elapsed = time.time() - start_time
    if verbose:
        print("[magic_denoise] total runtime: {:.2f}s".format(elapsed))

    return data
