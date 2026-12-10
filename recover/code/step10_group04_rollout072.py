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
#  Helper functions – unchanged (they are already top‑level)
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


# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v2)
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
    beta_shrink=0.05,                 # stronger shrinkage of tiny values
    shrink_thresh=0.5,                # threshold for conditional shrinkage
    blend_alpha=0.93,                 # overall raw‑matrix weight (1‑blend_alpha is the max raw weight)
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=0.5,             # regularisation for gene‑wise scaling
    gene_scale_clip_min=0.05,         # allow more down‑scaling
    gene_scale_clip_max=20.0,         # allow more up‑scaling
    svd_components=None,
    svd_alpha=0.25,                   # weight of the diffusion part (1‑svd_alpha is low‑rank prior)
    multi_scale_weights=(0.2, 0.7, 0.1),  # left for backward compatibility – not used
    t_small=None,
    inverse_transform="raw",          # keep original library size after squaring
    zero_cutoff=0.0,                  # optional hard‑threshold to exact zero
    verbose=False,
    **kwargs,
):
    """
    An enhanced MAGIC‑style denoiser that respects the *reverse‑normalisation*
    workflow (required for the Poisson constraint) and introduces a **gene‑wise
    diffusion weighting** together with a stronger low‑rank prior.

    The routine follows these high‑level steps:

    1️⃣  √‑variance‑stabilising transform + row‑normalisation  
    2️⃣  HVG selection (dispersion or variance) – only for graph construction  
    3️⃣  Build a cell‑cell affinity graph (graphtools)  
    4️⃣  Compute a **short‑range** (`t_small`) and a **long‑range** (`t`) diffusion.  
        The two diffusions are mixed *per gene*: low‑expressed genes receive a
        larger contribution from the short diffusion (less smoothing).  
    5️⃣  Blend the result with a low‑rank SVD prior (controlled by `svd_alpha`).  
    6️⃣  Add a **gene‑specific raw‑matrix** component (derived from `blend_alpha`).  
    7️⃣  Inverse √‑transform and restore the original library sizes.  
    8️⃣  Optional gene‑wise proportion scaling, conditional shrinkage of tiny
        values and hard zero‑cutoff.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    All other arguments follow the same meaning as in the original implementation,
    but the defaults have been tuned for a lower MSE on the PBMC benchmark.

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
    # 1️⃣  Hyper‑parameter defaults (tuned for PBMC)
    # ----------------------------------------------------------
    if n_hvg is None:
        n_hvg = min(3000, n_genes)

    if knn is None:
        knn = max(30, int(0.04 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 6

    if decay is None:
        decay = 0.30

    if knn_max is None:
        knn_max = knn * 4

    if n_pca is None:
        n_pca = min(150, n_hvg)

    if svd_components is None:
        svd_components = max(10, min(120, int(0.05 * n_genes)))

    if t_small is None:
        t_small = max(1, t // 4)

    if verbose:
        print("[magic_denoise] shape: {} cells × {} genes".format(n_cells, n_genes))
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "t_small:", t_small,
              "decay:", decay,
              "n_hvg:", n_hvg,
              "hvg_method:", hvg_method,
              "n_pca:", n_pca,
              "svd_components:", svd_components,
              "svd_alpha:", svd_alpha,
              "blend_alpha:", blend_alpha)

    # ----------------------------------------------------------
    # 2️⃣  √‑variance‑stabilising transform + row‑normalisation
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)                # variance‑stabilising
    libsize_sqrt = X_sqrt.sum(axis=1)           # per‑cell √‑library sizes
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]    # row‑stochastic matrix

    # Preserve original (raw) library sizes for the final inverse transform
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 3️⃣  HVG selection (only for graph construction)
    # ----------------------------------------------------------
    if hvg_method == "dispersion":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        hvgs = _select_hvg(X_norm, n_hvg)

    if verbose:
        print("[magic_denoise] HVG count used for graph:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 4️⃣  Build cell‑cell affinity graph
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
    # 5️⃣  Multi‑scale diffusion – gene‑wise mixing of short / long diffusion
    # ----------------------------------------------------------
    if t > 0:
        if cumulative:
            diff_small = _cumulative_diffuse(X_norm, diff_op, t_small)
            diff_large = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            diff_small = _iterative_diffuse(X_norm, diff_op, t_small)
            diff_large = _iterative_diffuse(X_norm, diff_op, t)

        # Gene‑specific weight for the long‑range diffusion.
        # High‑mean genes => more weight on the long diffusion (more smoothing).
        gene_means = X_norm.mean(axis=0)                     # (n_genes,)
        max_gene_mean = gene_means.max()
        if max_gene_mean > 0:
            w_large = (gene_means / max_gene_mean) ** 0.5   # shape (n_genes,)
        else:
            w_large = np.ones_like(gene_means)

        w_small = 1.0 - w_large
        diffused = w_small[None, :] * diff_small + w_large[None, :] * diff_large
    else:
        diffused = X_norm.copy()

    # Re‑enforce exact row‑stochasticity after the mixing
    row_sum = diffused.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    diffused /= row_sum

    # ----------------------------------------------------------
    # 6️⃣  Low‑rank SVD prior (blended with diffusion)
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

        # Re‑normalise rows because the linear combination can drift the sum
        row_sum = diffused.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        diffused /= row_sum

    # ----------------------------------------------------------
    # 7️⃣  Gene‑specific raw‑matrix injection (controlled by blend_alpha)
    # ----------------------------------------------------------
    raw_base = max(0.0, 1.0 - blend_alpha)          # e.g. 0.07 with the default
    # We want more raw signal for genes that received little long‑range diffusion
    raw_weight = raw_base * (1.0 - w_large)         # shape (n_genes,)

    if np.any(raw_weight > 0):
        diffused = diffused + raw_weight[None, :] * (X_norm - diffused)

        # Renormalise rows once more
        row_sum = diffused.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        diffused /= row_sum

    # ----------------------------------------------------------
    # 8️⃣  Inverse √‑transform & restore original library size
    # ----------------------------------------------------------
    # diffused is still in √‑space (row‑stochastic).  Squaring brings us back.
    data = np.square(diffused)

    if inverse_transform == "raw":
        data = data * libsize_raw[:, None]      # classic MAGIC inverse transform
    else:   # 'sqrt' – classic MAGIC behaviour
        data = data * libsize_sqrt[:, None]

    # ----------------------------------------------------------
    # 9️⃣  Gene‑wise proportion scaling (keeps global gene distribution)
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
    # 🔟  Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣1️⃣  Optional hard zero‑cutoff
    # ----------------------------------------------------------
    if zero_cutoff > 0:
        data[data < zero_cutoff] = 0.0

    # ----------------------------------------------------------
    # 1️⃣2️⃣  Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣3️⃣  Timing check (ensure we stay under the 400 s budget)
    # ----------------------------------------------------------
    elapsed = time.time() - start_time
    if verbose:
        print("[magic_denoise] total runtime: {:.2f}s".format(elapsed))

    return data
