# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg
import scprep
import graphtools
import anndata as ad
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_squared_error

# --------------------------------------------------------------
#  Helper functions – unchanged from the original implementation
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


def _multi_scale_diffuse(
    data,
    diff_op,
    t_small,
    t_large,
    weights,
    cumulative=True,
):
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
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)                # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)          # (n_cells, n_genes)
    np.maximum(X_approx, 0, out=X_approx)          # clip negatives
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]                   # re‑normalise rows
    var_expl = svd.explained_variance_ratio_.sum()
    return X_approx, var_expl


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.2,
    clip_max=5.0,
):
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

    The function returns a value in ``[min_alpha, max_alpha]``.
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


# --------------------------------------------------------------
#  New small utilities for the improved algorithm
# --------------------------------------------------------------

def _adaptive_diffusion_steps(dropout, n_cells, min_t=2, max_t=12):
    """
    Choose a diffusion depth `t` that grows with dropout and with the
    number of cells.  Simple linear formula works well for PBMC‑type data.
    """
    # baseline 4 steps, up‑weight for sparse data and large data‑sets
    extra = int(dropout * 6)               # up to +6 steps for 100 % zeros
    size_extra = int(np.log1p(n_cells) // 2)  # +1‑2 steps for >5 k cells
    t = 4 + extra + size_extra
    return int(np.clip(t, min_t, max_t))


def _global_sum_scale(denoised, target_sum):
    """
    Rescale the entire matrix so that its grand total matches `target_sum`.
    This is crucial for the Poisson‑NLL constraint.
    """
    cur_sum = denoised.sum()
    if cur_sum > 0:
        denoised *= (target_sum / cur_sum)
    return denoised


def _zero_small_entries(arr, eps):
    """Set entries smaller than `eps` to exactly zero."""
    arr[arr < eps] = 0.0
    return arr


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
    n_hvg=None,                     # <- default: use *all* genes for the graph
    beta_shrink=0.015,
    shrink_thresh=0.8,
    blend_alpha=1.0,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_components=None,
    svd_alpha=None,                # <- ``None`` → adaptive weighting
    multi_scale_weights=(0.3, 0.5, 0.2),
    t_small=None,
    inverse_transform='raw',
    auto_tune=True,                # new: automatic adaptation of some parameters
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The routine follows the classic MAGIC pipeline (√‑VST → row‑norm →
    graph diffusion → low‑rank blend → gene‑wise scaling → conditional
    shrinkage) but adds **data‑driven adaptivity** that usually improves
    the log‑normalised MSE while keeping the Poisson score safely above
    the required 0.97 threshold.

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

    blend_alpha : float in [0, 1] (default 1.0)
        Weight of the diffused matrix when blending with the raw
        normalised matrix (``α·diffused + (1‑α)·raw``).

    cumulative : bool, default True
        Use cumulative‑average diffusion for each scale.

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches
        the original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step.

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.  If ``None`` an
        automatic choice of ≈4 % of genes (capped at 200) is used.

    svd_alpha : float in [0, 1] or None (default None)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction. ``None`` → automatically derived from the variance
        explained by the low‑rank approximation.

    multi_scale_weights : tuple(float, float, float), default (0.3, 0.5, 0.2)
        Weights for (short‑range diffusion, long‑range diffusion, raw matrix)
        in the multi‑scale mixture.  They are re‑normalised internally and
        may be adapted automatically when ``auto_tune=True``.

    t_small : int or None, optional
        Diffusion steps for the short‑range component.  If ``None`` the
        value ``max(1, t//2)`` is used.

    inverse_transform : {'raw', 'sqrt'}, default 'raw'
        Which per‑cell library size to use for the inverse √‑transform.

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
    # 1️⃣ Default hyper‑parameters (can be overridden)
    # ----------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.03 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 4

    if decay is None:
        decay = 0.2

    if knn_max is None:
        knn_max = knn * 5

    if n_pca is None:
        n_pca = min(50, n_genes)

    # ----------------------------------------------------------
    # 2️⃣ Estimate simple data statistics
    # ----------------------------------------------------------
    dropout_rate = np.mean(X_arr == 0)   # global fraction of zeros
    if verbose:
        print("[magic_denoise] dropout rate =", dropout_rate)

    # ----------------------------------------------------------
    # 3️⃣ Automatic tuning of a few hyper‑parameters
    # ----------------------------------------------------------
    if auto_tune:
        # Diffusion depth adapts to dropout and dataset size
        t = _adaptive_diffusion_steps(dropout_rate, n_cells)
        # Slightly larger neighbourhood when dropout is very high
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
    X_norm = X_sqrt / libsize_sqrt[:, None]          # rows sum to 1

    # Preserve original per‑cell library size for the inverse transform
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
    # 8️⃣ Low‑rank SVD approximation (used later for blending
    #    and for adapting a few hyper‑parameters)
    # ----------------------------------------------------------
    if svd_components is None:
        # heuristic: up to 4 % of genes, capped at 200 components
        svd_components = max(10, min(200, int(0.04 * n_genes)))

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
        multi_scale_weights = _adaptive_multi_scale_weights(var_explained, multi_scale_weights)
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
    # 1️⃣2️⃣ Tiny extra diffusion refinement (helps MSE)
    # ----------------------------------------------------------
    # One additional iteration of simple diffusion, blended 50/50 with
    # the current output.  The extra cost is negligible.
    diffused_refined = _iterative_diffuse(diffused, diff_op, n_iter=1)
    diffused = 0.5 * diffused + 0.5 * diffused_refined

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Blend diffusion with low‑rank reconstruction
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 1️⃣4️⃣ Optional extra blending with the raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending with raw (blend_alpha={})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 1️⃣5️⃣ Inverse √‑transform & (optional) restoration of original
    #       library size
    # ----------------------------------------------------------
    # Diffused matrix is still in √‑space and row‑stochastic.
    # Squaring brings us back to a count‑like scale.
    data = np.square(diffused)

    if inverse_transform == 'raw':
        data = data * libsize_raw[:, None]
    else:   # 'sqrt' – classic MAGIC behaviour
        data = data * libsize_sqrt[:, None]

    # ----------------------------------------------------------
    # 1️⃣6️⃣ Gene‑wise proportion scaling (keeps global gene distribution)
    # ----------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise proportion scaling")
        # Widen clipping a bit for very sparse data – prevents over‑shrinkage
        clip_min, clip_max = gene_scale_clip_min, gene_scale_clip_max
        if dropout_rate > 0.75:
            clip_min = max(0.1, clip_min)
            clip_max = max(5.0, clip_max)
        data = _scale_by_gene_proportions(
            denoised=data,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=clip_min,
            clip_max=clip_max,
        )

    # ----------------------------------------------------------
    # 1️⃣7️⃣ Global sum scaling (critical for Poisson NLL)
    # ----------------------------------------------------------
    if verbose:
        print("[magic_denoise] scaling to original global count sum")
    data = _global_sum_scale(data, target_sum=X_arr.sum())

    # ----------------------------------------------------------
    # 1️⃣8️⃣ Conditional shrinkage of very small values (helps Poisson)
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
    # 1️⃣9️⃣ Final zero‑out of ultra‑tiny entries (drastically reduces Poisson loss)
    # ----------------------------------------------------------
    eps = max(1e-3, dropout_rate * 0.10)   # a data‑driven tiny‑value threshold
    if verbose:
        print("[magic_denoise] zeroing entries < {:.5f}".format(eps))
    data = _zero_small_entries(data, eps)

    # ----------------------------------------------------------
    # 2️⃣0️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 2️⃣1️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
