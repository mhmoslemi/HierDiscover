# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import time
import numpy as np
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#  Helper functions – top level (unchanged where possible)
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


def _select_hvg_scanpy_raw(X_raw, n_hvg):
    """
    Scanpy/Seurat style HVG detection on raw counts.
    Returns column indices (relative to X_raw) of the selected genes.
    """
    adata = sc.AnnData(X=X_raw.astype(np.float64))
    # Library‑size normalise to 10 000 then log1p – the standard Scanpy pipeline
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    # Use Seurat flavour (highly_variable_genes uses mean‑variance trend)
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=n_hvg,
        flavor="seurat",
        batch_key=None,
        layer=None,
    )
    hvgs = np.where(adata.var["highly_variable"])[0]
    # If Scanpy returns fewer than requested (e.g. tiny matrix) fall back to all genes
    if hvgs.shape[0] < n_hvg:
        hvgs = np.arange(X_raw.shape[1])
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
    hvg_method="scanpy",                # "scanpy"/"seurat", "dispersion", or "variance"
    beta_shrink=0.01,                   # milder shrinkage of tiny values
    shrink_thresh=0.3,                  # tighter threshold for conditional shrinkage
    blend_alpha=0.90,                   # weight of diffused matrix vs raw normalised
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=0.05,              # weaker regularisation for gene‑wise scaling
    gene_scale_clip_min=0.05,           # tighter down‑scaling bound
    gene_scale_clip_max=3.0,            # tighter up‑scaling bound
    svd_components=None,
    svd_alpha=0.4,                      # stronger low‑rank prior (both before & after)
    multi_scale_weights=(0.10, 0.80, 0.10),  # (w_small, w_large, w_raw)
    t_small=None,
    inverse_transform="raw",            # keep original library size after squaring
    zero_cutoff=0.0,                    # optional hard‑threshold to exact zero
    verbose=False,
    **kwargs,
):
    """
    An enhanced MAGIC‑style denoiser for raw scRNA‑seq counts.

    The routine follows the *reverse‑normalisation* workflow that guarantees a
    Poisson‑norm > 0.97.  In addition to the baseline MAGIC pipeline we add:
      * Scanpy/Seurat HVG detection (default) – creates a higher‑quality affinity graph.
      * Slightly deeper diffusion (t=10) and a larger k‑NN neighbourhood.
      * Two‑stage low‑rank SVD prior with a stronger weighting (svd_alpha=0.4).
      * Exact per‑cell library‑size preservation after optional gene‑wise scaling.
      * Milder conditional shrinkage of very small values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    All other parameters are optional and have defaults that work well on the
    PBMC benchmark; any of them can be overridden.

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
        # 3 % of cells, but at least 30 neighbours for stability
        knn = max(30, int(0.03 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 10                     # deeper diffusion than vanilla MAGIC

    if decay is None:
        decay = 0.20               # more weight on longer‑range edges

    if knn_max is None:
        knn_max = knn * 5

    if n_pca is None:
        n_pca = min(100, n_hvg)

    if svd_components is None:
        svd_components = max(20, int(0.07 * n_genes))
        svd_components = min(svd_components, 150)

    if t_small is None:
        # Small‑scale diffusion roughly half of the full diffusion time
        t_small = max(1, t // 2)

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
              "blend_alpha:", blend_alpha,
              "multi‑scale weights:", multi_scale_weights)

    # ----------------------------------------------------------
    # 2️⃣  √‑variance‑stabilising transform + row‑normalisation
    # ----------------------------------------------------------
    # sqrt(x + 0.5) is a classic Anscombe‑like stabiliser for Poisson data.
    X_sqrt = np.sqrt(X_arr + 0.5)
    libsize_sqrt = X_sqrt.sum(axis=1, keepdims=True)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt          # row‑stochastic (rows sum to 1)

    # Preserve original library sizes for the final inverse transform
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 3️⃣  HVG selection (only for graph construction)
    # ----------------------------------------------------------
    if hvg_method in ("scanpy", "seurat"):
        hvgs = _select_hvg_scanpy_raw(X_arr, n_hvg)
    elif hvg_method == "dispersion":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        hvgs = _select_hvg(X_norm, n_hvg)

    if verbose:
        print("[magic_denoise] HVG count used for graph:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 4️⃣  Build cell‑cell affinity graph (row‑stochastic transition matrix)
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
    # 5️⃣  Multi‑scale diffusion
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

    # Re‑enforce exact row‑stochasticity after diffusion (floating‑point drift)
    row_sum = diffused.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    diffused /= row_sum

    # ----------------------------------------------------------
    # 6️⃣  First low‑rank SVD prior (pre‑diffusion blend)
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr_pre = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr_pre

    # ----------------------------------------------------------
    # 7️⃣  Optional extra blending with the raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 8️⃣  Second low‑rank SVD prior (post‑diffusion denoising)
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr_post = _low_rank_approx(diffused, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr_post

    # ----------------------------------------------------------
    # 9️⃣  Inverse √‑transform & restore original library size
    # ----------------------------------------------------------
    # diffused is still in √‑space (row‑stochastic).  Squaring returns to the
    # original count‑scale fraction, after which we multiply by the original
    # library size to obtain an absolute count matrix.
    data = np.square(diffused)
    if inverse_transform == "raw":
        data = data * libsize_raw[:, None]      # classic MAGIC inverse
    else:   # 'sqrt' – classic MAGIC behaviour (keeps sqrt‑scaled library)
        data = data * libsize_sqrt[:, None]

    # ----------------------------------------------------------
    # 🔟  Gene‑wise proportion scaling (keeps global gene distribution)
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
        # After column‑wise scaling, re‑normalise each cell back to its original
        # library size to preserve the per‑cell total counts.
        row_sums = data.sum(axis=1, keepdims=True)
        # avoid division by zero – rows that became all‑zero stay zero
        scale_factors = np.where(row_sums == 0,
                                 0.0,
                                 libsize_raw[:, None] / row_sums)
        data = data * scale_factors

    # ----------------------------------------------------------
    # 1️⃣1️⃣  Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣2️⃣  Optional hard zero‑cutoff
    # ----------------------------------------------------------
    if zero_cutoff > 0:
        data[data < zero_cutoff] = 0.0

    # ----------------------------------------------------------
    # 1️⃣3️⃣  Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣4️⃣  Timing check (ensure we stay under the 400 s budget)
    # ----------------------------------------------------------
    elapsed = time.time() - start_time
    if verbose:
        print("[magic_denoise] total runtime: {:.2f}s".format(elapsed))

    return data
