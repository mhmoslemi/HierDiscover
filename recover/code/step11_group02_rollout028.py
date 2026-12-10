# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata as ad
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_squared_error

# --------------------------------------------------------------
#  Helper functions – all top‑level as required
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """Return column indices of the most variable genes."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _cumulative_diffuse(data, diff_op, n_iter):
    """Cumulative‑average diffusion (I + P + … + Pⁿ)/(n+1) @ data."""
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (n_iter + 1)


def _iterative_diffuse(data, diff_op, n_iter):
    """Simple Pⁿ diffusion (no averaging)."""
    out = data.copy()
    for _ in range(n_iter):
        out = diff_op.dot(out)
    return out


def _multi_scale_diffuse(data, diff_op, t_small, t_large,
                         weights, cumulative=True):
    """
    Convex combination of a short‑range diffusion,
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


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using truncated SVD.
    The result is forced back to a stochastic matrix (rows sum to 1).
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy(), 0.0
    svd = TruncatedSVD(n_components=n_components,
                       random_state=random_state)
    low = svd.fit_transform(X_norm)                # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)          # (n_cells, n_genes)
    np.maximum(X_approx, 0, out=X_approx)          # clip negatives
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]                   # re‑normalise rows
    var_expl = svd.explained_variance_ratio_.sum()
    return X_approx, var_expl


def _scale_by_gene_proportions(denoised, original,
                               lam=1.0,
                               clip_min=0.2,
                               clip_max=5.0):
    """
    Rescale each gene so that its global proportion matches the original
    data (the scaling used by the original MAGIC implementation).
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _shrink_small_values(X, beta=0.015, thresh=0.8):
    """
    Conditional shrinkage of very small positive entries.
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


def _determine_svd_alpha(var_explained, min_alpha=0.1, max_alpha=0.9):
    """
    Adaptive weighting for the diffusion vs. low‑rank blend.

    ``var_explained`` is the cumulative variance explained by the low‑rank
    approximation (0 ≤ var_explained ≤ 1).  When the data are highly
    low‑dimensional we want to rely more on the low‑rank component
    (small ``svd_alpha``).  Conversely, for noisy data we favour the
    diffusion (large ``svd_alpha``).
    """
    svd_alpha = 1.0 - var_explained
    return np.clip(svd_alpha, min_alpha, max_alpha)


def _adaptive_multi_scale_weights(var_expl, base_weights):
    """
    Adjust the three multi‑scale weights (short, long, raw) depending on
    how much variance the low‑rank SVD explains.

    - If the data are already low‑dimensional (high ``var_expl``) we put
      more emphasis on the raw component to avoid over‑smoothing.
    - If the data look noisy (low ``var_expl``) we emphasise the short‑range
      diffusion and reduce the raw contribution.
    """
    w_small, w_large, w_raw = base_weights
    if var_expl > 0.75:
        # well‑behaved data → keep more raw signal
        w_small, w_large, w_raw = 0.2, 0.3, 0.5
    elif var_expl > 0.5:
        # moderate case → original defaults
        w_small, w_large, w_raw = 0.3, 0.5, 0.2
    else:
        # noisy data → strong smoothing, little raw
        w_small, w_large, w_raw = 0.4, 0.5, 0.1
    return (w_small, w_large, w_raw)


def _adaptive_shrink_params(var_expl, default_beta, default_thresh):
    """
    Make the shrinkage of tiny values stronger when the low‑rank SVD
    explains little variance (i.e. the data are noisy).  Returns
    ``(beta, thresh)``.
    """
    if var_expl > 0.7:
        # well‑behaved data → be gentle
        return max(0.008, default_beta * 0.5), min(0.6, default_thresh * 0.75)
    elif var_expl < 0.4:
        # noisy data → stronger shrinkage
        return min(0.03, default_beta * 2), max(0.9, default_thresh * 1.25)
    else:
        return default_beta, default_thresh


def _adaptive_blend_alpha(dropout_rate, min_alpha=0.85, max_alpha=1.0):
    """
    Compute a raw‑blend weight based on the observed dropout.
    High dropout → keep a diffusion‑dominant blend (α close to 1).
    Low dropout → allow a modest amount of the raw matrix (α slightly
    below 1) to reduce oversmoothing.
    """
    # dropout_rate ∈ [0,1]; we map it linearly to [max_alpha, min_alpha]
    # i.e. α = max_alpha - (max_alpha - min_alpha) * dropout_rate
    blend = max_alpha - (max_alpha - min_alpha) * dropout_rate
    return np.clip(blend, min_alpha, max_alpha)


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
    n_hvg=None,                     # <- default: use *all* genes for the graph
    beta_shrink=0.015,
    shrink_thresh=0.8,
    blend_alpha=None,               # <- if None, adaptive based on dropout
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_components=None,
    svd_alpha=None,                # <- ``None`` → adaptive weighting
    multi_scale_weights=(0.3, 0.5, 0.2),
    t_small=None,
    inverse_transform='sqrt',       # kept for backward compatibility
    auto_tune=True,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The pipeline follows the classic MAGIC steps (√‑VST → row‑norm →
    graph diffusion → low‑rank blend → gene‑wise scaling → conditional
    shrinkage) with three key improvements:

    1. **Exact inverse √‑transform** (multiply by the original √‑library
       size, square and subtract the 0.5 offset).
    2. **Adaptive raw‑blend weight** driven by dropout rate.
    3. **Data‑driven shrinkage parameters** derived from the variance
       explained by the low‑rank SVD.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`. Reasonable defaults are set
        automatically; they may be overridden for special use‑cases.

    n_hvg : int or None, optional (default None)
        Number of highly‑variable genes used to construct the cell‑cell
        graph. ``None`` → use *all* genes.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive entries
        (helps the Poisson loss).

    blend_alpha : float in [0, 1] or None (default None)
        Weight of the diffused matrix when blending with the raw
        row‑stochastic matrix. ``None`` → adapt from dropout rate.

    cumulative : bool, default True
        Use cumulative‑average diffusion for each scale.

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches
        the original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step.

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.  If ``None`` an
        automatic choice of ≈4 % of genes (capped at 80) is used.

    svd_alpha : float in [0, 1] or None (default None)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction. ``None`` → automatically derived from the variance
        explained by the low‑rank approximation.

    multi_scale_weights : tuple(float, float, float), default (0.3, 0.5, 0.2)
        Weights for (short‑range diffusion, long‑range diffusion, raw
        matrix) in the multi‑scale mixture. They are re‑normalised
        internally and may be adapted automatically when ``auto_tune=True``.

    t_small : int or None, optional
        Diffusion steps for the short‑range component.  If ``None`` the
        value ``max(1, t//2)`` is used.

    inverse_transform : {'sqrt', 'raw'}, default 'sqrt'
        Kept for compatibility; only ``'sqrt'`` is supported in the
        improved version (the exact inverse √‑transform).

    auto_tune : bool, default True
        Switch on data‑driven adaptation of ``knn``, ``t``,
        ``multi_scale_weights`` and shrinkage parameters.

    verbose : bool, default False
        Print progress information.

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
    # 1️⃣ Hyper‑parameter defaults (may be overridden later)
    # ----------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.03 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 4  # default diffusion depth

    if decay is None:
        decay = 0.2

    if knn_max is None:
        knn_max = knn * 5

    if n_pca is None:
        n_pca = min(50, n_genes)

    # ----------------------------------------------------------
    # 2️⃣ Estimate dataset sparsity (dropout)
    # ----------------------------------------------------------
    dropout_rate = np.mean(X_arr == 0)
    if verbose:
        print("[magic_denoise] dropout rate =", dropout_rate)

    # ----------------------------------------------------------
    # 3️⃣ Automatic tuning of a few hyper‑parameters
    # ----------------------------------------------------------
    if auto_tune:
        # increase diffusion time for very sparse data
        t = max(3, min(10, t + int(dropout_rate * 2)))
        # raise knn a little when dropout is extreme
        knn = max(knn, int(0.04 * n_cells))

    # ----------------------------------------------------------
    # 4️⃣ √‑variance‑stabilising transform (Anscombe)
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 5️⃣ Row‑stochastic normalisation in the √‑space
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]      # rows sum to 1

    # Preserve raw library size for optional checks (not used in the
    # exact inverse, kept for backward compatibility)
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 6️⃣ HVG selection (only for graph construction)
    # ----------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs used for graph:", hvgs.size)
    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 7️⃣ Build cell‑cell graph with graphtools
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
    # 8️⃣ Low‑rank SVD approximation (used later for blending and for
    #    adapting a few hyper‑parameters)
    # ----------------------------------------------------------
    if svd_components is None:
        svd_components = max(10, min(80, int(0.04 * n_genes)))   # heuristic

    X_lr, var_explained = _low_rank_approx(X_norm, svd_components, rnd)
    if verbose:
        print("[magic_denoise] low‑rank SVD: var_explained = {:.3f}".format(var_explained))

    # ----------------------------------------------------------
    # 9️⃣ Adaptive blending weight for diffusion vs. low‑rank
    # ----------------------------------------------------------
    if svd_alpha is None:
        svd_alpha = _determine_svd_alpha(var_explained)
        if verbose:
            print(f"[magic_denoise] adaptive svd_alpha={svd_alpha:.3f}")

    # ----------------------------------------------------------
    # 🔟 Adaptive multi‑scale diffusion weights
    # ----------------------------------------------------------
    if auto_tune:
        multi_scale_weights = _adaptive_multi_scale_weights(
            var_explained, multi_scale_weights
        )
        if verbose:
            print("[magic_denoise] adaptive multi‑scale weights:", multi_scale_weights)

    # ----------------------------------------------------------
    # 1️⃣1️⃣ Multi‑scale diffusion (short + long + raw)
    # ----------------------------------------------------------
    if t > 0:
        if t_small is None:
            t_small = max(1, t // 2)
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
    # 1️⃣2️⃣ Blend diffusion with low‑rank reconstruction
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Optional extra blending with the raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha is None:
        # auto‑derive weight from dropout (high dropout → α≈1)
        blend_alpha = _adaptive_blend_alpha(dropout_rate,
                                            min_alpha=0.85,
                                            max_alpha=1.0)
    blend_alpha = np.clip(blend_alpha, 0.0, 1.0)

    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending with raw (blend_alpha={})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 1️⃣4️⃣ Exact inverse √‑transform
    # ----------------------------------------------------------
    # At this point `diffused` lives in the row‑stochastic √‑space.
    # To go back to count‑like values we first un‑normalise with the
    # original √‑library sizes, then square and subtract the constant
    # added before the forward transform.
    data = diffused * libsize_sqrt[:, None]   # back to sqrt(count+0.5)
    np.square(data, out=data)                # (count + 0.5)
    data -= 0.5
    np.maximum(data, 0, out=data)            # enforce non‑negativity

    # ----------------------------------------------------------
    # 1️⃣5️⃣ Gene‑wise proportion scaling (keeps global gene distribution)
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
    # 1️⃣6️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink is not None and beta_shrink > 0:
        if auto_tune:
            beta_shrink, shrink_thresh = _adaptive_shrink_params(
                var_explained, beta_shrink, shrink_thresh
            )
            if verbose:
                print(f"[magic_denoise] adaptive shrink params: β={beta_shrink:.4f}, thresh={shrink_thresh:.2f}")

        if verbose:
            print("[magic_denoise] applying conditional shrinkage")
        data = _shrink_small_values(data, beta=beta_shrink, thresh=shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣7️⃣ Numerical safety – enforce non‑negativity (again)
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣8️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
