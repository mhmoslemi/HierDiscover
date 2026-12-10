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


def _transform_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform to raw counts.
    - sqrt(x + 0.5)  (default)
    - 2·sqrt(x + 3/8) (Anscombe) if ``use_anscombe`` is True.
    Returns the transformed matrix and the constant that has been added.
    """
    X = X.astype(np.float64, copy=False)
    if use_anscombe:
        const = 3.0 / 8.0
        return 2.0 * np.sqrt(X + const), const
    else:
        const = 0.5
        return np.sqrt(X + const), const


def _inverse_transform(diffused, libsize, const, method):
    """
    Undo the variance‑stabilising transform.

    Parameters
    ----------
    diffused : np.ndarray
        Row‑stochastic matrix after diffusion (still in the transformed space).
    libsize : np.ndarray, shape (n_cells,)
        The per‑cell library size **in the transformed space** (i.e. the row
        sums used for normalisation before diffusion).
    const : float
        The constant that was added before the forward transform (0.5 or 3/8).
    method : {'sqrt', 'raw'}
        * ``'sqrt'``  – exact inverse of the sqrt‑transform:
          X̂ = (diffused·libsize)² – const
        * ``'raw'``   – legacy approximation used by the original MAGIC
          implementation: X̂ = (diffused)² · libsize_raw
    Returns
    -------
    X_hat : np.ndarray
        Denoised count matrix (still float, non‑negative).
    """
    if method == "sqrt":
        # diffused rows sum to 1 → multiply back by the original transformed library size
        X_trans_hat = diffused * libsize[:, None]
        X_hat = np.square(X_trans_hat) - const
    else:
        # legacy approximation (kept for backward compatibility)
        X_hat = np.square(diffused) * libsize[:, None]

    # Numerical safety
    np.maximum(X_hat, 0, out=X_hat)
    return X_hat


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
    beta_shrink=0.04,                 # shrinkage strength for tiny values
    shrink_thresh=0.5,                # threshold for conditional shrinkage
    blend_alpha=0.95,                 # weight of diffused matrix vs raw normalised
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.05,         # relaxed clipping – helps MSE
    gene_scale_clip_max=15.0,         # broader upper bound
    svd_components=None,
    svd_alpha=0.35,                   # weight of diffusion output vs low‑rank prior
    multi_scale_weights=(0.2, 0.6, 0.2),  # (w_small, w_large, w_raw)
    t_small=None,
    raw_smooth_weight=0.12,           # extra one‑step neighbour smoothing
    inverse_transform="sqrt",         # {'sqrt','raw'} – exact inverse is preferred
    zero_cutoff=0.0,                  # optional hard‑threshold to exact zero
    use_anscombe=False,              # optional variance‑stabilising transform
    verbose=False,
    **kwargs,
):
    """
    An improved MAGIC‑style denoiser that respects the “reverse‑normalisation”
    workflow (crucial for the Poisson‑norm constraint) and adds a few
    refinements that lower the MSE on the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix.

    knn, t, n_pca, decay, knn_max, random_state, n_jobs : forwarded to
        ``graphtools.Graph``.

    n_hvg, hvg_method, hvg_min_mean : control highly‑variable‑gene (HVG)
        selection for graph construction.

    beta_shrink, shrink_thresh : conditional shrinkage of very small
        positive entries.

    blend_alpha : weight of the diffusion output when blending with the
        raw normalised matrix (α·diffused + (1‑α)·raw).

    cumulative : whether cumulative‑average diffusion is used for each
        scale (True) or plain matrix powers (False).

    gene_scaling, gene_scal_lambda, gene_scale_clip_min,
    gene_scale_clip_max : gene‑wise proportion scaling after inverse
        transformation.

    svd_components, svd_alpha : low‑rank SVD prior and its mixing weight.

    multi_scale_weights, t_small : multi‑scale diffusion parameters.

    raw_smooth_weight : extra blending weight for a one‑step neighbour
        smoothing of the **raw** normalised matrix.

    inverse_transform : {'sqrt','raw'} – default ``'sqrt'`` gives the exact
        inverse of the √‑transform and yields the best Poisson‑norm.

    zero_cutoff : if >0, forces all values below this threshold to exact
        zero.

    use_anscombe : if True, uses the Anscombe transform
        (2·√(x+3/8)) instead of the simple sqrt.

    verbose : print progress messages.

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
        knn = max(30, int(0.025 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 5                     # modest depth: enough smoothing, not over‑smoothing
    if decay is None:
        decay = 0.2               # stronger locality than the classic default
    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(2000, n_genes) if n_genes > 2000 else n_genes

    if n_pca is None:
        n_pca = min(150, n_genes)

    if svd_components is None:
        svd_components = max(10, min(80, int(0.04 * n_genes)))   # ~4 % of genes

    if verbose:
        print("[magic_denoise] data shape =", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "n_hvg:", n_hvg, "hvg_method:", hvg_method,
              "n_pca:", n_pca, "svd_components:", svd_components)

    # ----------------------------------------------------------
    # 2️⃣ Variance‑stabilising transform (√ or Anscombe)
    # ----------------------------------------------------------
    X_trans, const = _transform_counts(X_arr, use_anscombe=use_anscombe)

    # ----------------------------------------------------------
    # 3️⃣ Library‑size normalisation in the transformed space
    # ----------------------------------------------------------
    libsize_trans = X_trans.sum(axis=1)
    libsize_trans[libsize_trans == 0] = 1.0
    X_norm = X_trans / libsize_trans[:, None]          # rows sum → 1

    # Keep the original raw library size for optional “raw” inverse transform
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
        print("[magic_denoise] HVG count used for graph:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 5️⃣ Build cell‑cell graph with Graphtools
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
    if raw_smooth_weight > 0:
        raw_smooth = diff_op.dot(X_norm)      # one diffusion step
    else:
        raw_smooth = None

    # ----------------------------------------------------------
    # 7️⃣ Multi‑scale diffusion
    # ----------------------------------------------------------
    if t > 0:
        if t_small is None:
            t_small = max(1, t // 4)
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
        diffused = (1.0 - raw_smooth_weight) * diffused + raw_smooth_weight * raw_smooth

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
    # 1️⃣1️⃣ Optional blending with the raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Inverse variance‑stabilising transform & restoration of library size
    # ----------------------------------------------------------
    data = _inverse_transform(
        diffused,
        libsize=libsize_trans if inverse_transform == "sqrt" else libsize_raw,
        const=const,
        method=inverse_transform,
    )

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Gene‑wise proportion scaling (keeps global gene distribution)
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
    # 1️⃣4️⃣ Conditional shrinkage of tiny positive values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣5️⃣ Optional hard zero‑cutoff
    # ----------------------------------------------------------
    if zero_cutoff > 0:
        data[data < zero_cutoff] = 0.0

    # ----------------------------------------------------------
    # 1️⃣6️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣7️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
