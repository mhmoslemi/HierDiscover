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
    """
    svd_alpha = 1.0 - var_explained
    return np.clip(svd_alpha, min_alpha, max_alpha)


def _adaptive_multi_scale_weights(var_expl):
    """
    Return a (short, long, raw) weight triple that adapts to the amount of
    signal captured by the low‑rank SVD.

    - High ``var_expl`` → keep a larger raw contribution (avoid over‑smoothing)
    - Low ``var_expl`` → put more weight on the diffusion components
    """
    if var_expl > 0.75:          # very well‑behaved data
        return (0.2, 0.2, 0.6)
    elif var_expl > 0.5:        # moderate
        return (0.4, 0.3, 0.3)
    else:                       # noisy data
        return (0.45, 0.45, 0.1)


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


def _low_rank_approx_adaptive(
    X_norm,
    max_components,
    target_var_expl,
    random_state,
):
    """
    Truncated SVD with ``max_components`` components, then keep only the
    smallest number of components that explain at least ``target_var_expl``
    of the variance.  Returns a row‑stochastic low‑rank reconstruction and
    the actually explained variance.
    """
    svd = TruncatedSVD(
        n_components=max_components,
        random_state=random_state,
    )
    low = svd.fit_transform(X_norm)                # (n_cells, max_components)
    cum_var = np.cumsum(svd.explained_variance_ratio_)
    # number of components needed to reach the target variance
    n_selected = np.searchsorted(cum_var, target_var_expl) + 1
    n_selected = max(1, min(max_components, n_selected))

    low_sel = low[:, :n_selected]                  # (n_cells, n_selected)
    comp_sel = svd.components_[:n_selected, :]    # (n_selected, n_genes)
    X_approx = low_sel @ comp_sel                   # (n_cells, n_genes)

    np.maximum(X_approx, 0, out=X_approx)         # clip negatives
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]                  # re‑normalize rows

    var_explained = cum_var[n_selected - 1]
    return X_approx, var_explained


def _choose_diffusion_time(dropout_rate, var_expl, t_default):
    """
    Choose a diffusion depth that is longer for sparse / noisy data and
    shorter when the data already contain a strong low‑rank signal.
    """
    # base time purely from dropout (2–7 steps)
    base = max(2, min(7, int(2 + dropout_rate * 5)))
    # shrink when variance is well explained
    adj = max(1, int(base * (1.0 - var_expl) + 1))
    # never exceed the user‑supplied default by a large margin
    return min(t_default * 2, max(1, adj))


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
    blend_alpha=1.0,
    cumulative=None,                # <- None → auto‑choose based on signal strength
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_components=None,            # <- None → adaptive selection
    svd_alpha=None,                 # <- ``None`` → adaptive weighting
    multi_scale_weights=(0.3, 0.5, 0.2),   # kept for backward compatibility
    t_small=None,
    inverse_transform='raw',
    auto_tune=True,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The routine follows the classic MAGIC pipeline (√‑VST → row‑norm →
    graph diffusion → low‑rank blend → gene‑wise scaling → conditional
    shrinkage) while adding several data‑driven adaptivity tricks that
    usually improve the log‑normalised MSE without breaking the Poisson
    constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`. Reasonable defaults are
        set automatically; they may be overridden for special use‑cases.

    n_hvg : int or None, optional (default None)
        Number of highly‑variable genes used to construct the cell‑cell
        graph. ``None`` → use *all* genes.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive entries
        (helps the Poisson loss).

    blend_alpha : float in [0, 1] (default 1.0)
        Weight of the diffused matrix when blending with the raw
        normalised matrix (``α·diffused + (1‑α)·raw``).

    cumulative : bool or None, default None
        If ``True`` use cumulative‑average diffusion, if ``False`` use
        plain Pⁿ diffusion; ``None`` → auto‑choose based on signal strength.

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches
        the original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step.

    svd_components : int or None, optional
        Upper bound for the number of singular vectors used in the
        low‑rank prior. If ``None`` an automatic choice based on the number
        of genes (capped at 80) is used.

    svd_alpha : float in [0, 1] or None (default None)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction. ``None`` → automatically derived from the variance
        explained by the low‑rank approximation.

    multi_scale_weights : tuple(float, float, float), default (0.3, 0.5, 0.2)
        Initial weights for (short‑range diffusion, long‑range diffusion,
        raw matrix). They are re‑normalised internally and may be adapted
        automatically when ``auto_tune=True``.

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

    # Convert to dense float64 (required for most downstream ops)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣ Hyper‑parameter defaults (may be overridden later)
    # ----------------------------------------------------------
    if knn is None:
        # a modest neighbourhood size that works well on many PBMC‑sized
        # data‑sets while keeping the diffusion operator sparse
        knn = max(15, int(0.015 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 4  # baseline diffusion depth

    if decay is None:
        decay = 0.2

    if knn_max is None:
        knn_max = knn * 5

    if n_pca is None:
        n_pca = min(50, n_genes)

    # ----------------------------------------------------------
    # 2️⃣ Estimate basic data properties
    # ----------------------------------------------------------
    dropout_rate = np.mean(X_arr == 0)   # fraction of zeros
    if verbose:
        print("[magic_denoise] dropout rate =", dropout_rate)

    # ----------------------------------------------------------
    # 3️⃣ Optional automatic tuning of a few hyper‑parameters
    # ----------------------------------------------------------
    if auto_tune:
        # A slightly larger k‑nn for very sparse data
        knn = max(knn, int(0.04 * n_cells))
        # Make the baseline diffusion depth a little more flexible
        t = max(3, min(8, t + int(dropout_rate * 2)))

    # ----------------------------------------------------------
    # 4️⃣ √‑variance‑stabilising transform (Anscombe)
    # ----------------------------------------------------------
    # Using sqrt(x + 0.5) – the classic VST for Poisson data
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
        metric='cosine',      # cosine distance works well after row‑normalisation
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic transition matrix

    # ----------------------------------------------------------
    # 8️⃣ Low‑rank SVD approximation (adaptive component number)
    # ----------------------------------------------------------
    if svd_components is None:
        # heuristic: roughly 4 % of genes, but never more than 80
        svd_components = max(10, min(80, int(0.04 * n_genes)))

    # Aim for at least 70 % variance explained; if we cannot reach it with
    # the chosen number we just keep whatever we have.
    target_var = 0.70
    X_lr, var_explained = _low_rank_approx_adaptive(
        X_norm,
        max_components=svd_components,
        target_var_expl=target_var,
        random_state=rnd,
    )
    if verbose:
        print("[magic_denoise] low‑rank SVD: var_explained = {:.3f}".format(var_explained))

    # ----------------------------------------------------------
    # 9️⃣ Adaptive blending weight for diffusion vs. low‑rank
    # ----------------------------------------------------------
    if svd_alpha is None:
        svd_alpha = _determine_svd_alpha(var_explained)
        if verbose:
            print(f"[magic_denoise] adaptive svd_alpha = {svd_alpha:.3f}")

    # ----------------------------------------------------------
    # 🔟 Adaptive multi‑scale diffusion weights
    # ----------------------------------------------------------
    if auto_tune:
        multi_scale_weights = _adaptive_multi_scale_weights(var_explained)
        if verbose:
            print("[magic_denoise] adaptive multi‑scale weights:", multi_scale_weights)

    # ----------------------------------------------------------
    # 1️⃣1️⃣ Choose diffusion depth (t) and cumulative vs iterative mode
    # ----------------------------------------------------------
    if cumulative is None:
        # When the low‑rank structure is strong we prefer plain diffusion
        cumulative = False if var_explained > 0.6 else True

    if auto_tune:
        t = _choose_diffusion_time(dropout_rate, var_explained, t)
        if verbose:
            print("[magic_denoise] adaptive diffusion steps t =", t)

    if t_small is None:
        t_small = max(1, t // 2)

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Multi‑scale diffusion (short + long + raw)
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
    # 1️⃣3️⃣ Blend diffusion with low‑rank reconstruction
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 1️⃣4️⃣ Optional extra blending with the raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] extra blending with raw (blend_alpha = {:.3f})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 1️⃣5️⃣ Inverse √‑transform & rescaling to original library size
    # ----------------------------------------------------------
    # Diffused matrix is still in √‑space and row‑stochastic.
    data = np.square(diffused)                     # back‑to “count‑like” scale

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
        data = _scale_by_gene_proportions(
            denoised=data,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ----------------------------------------------------------
    # 1️⃣7️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink is not None and beta_shrink > 0:
        if auto_tune:
            beta_shrink, shrink_thresh = _adaptive_shrink_params(
                var_explained, beta_shrink, shrink_thresh
            )
            if verbose:
                print(f"[magic_denoise] adaptive shrink params: beta={beta_shrink:.4f}, thresh={shrink_thresh:.2f}")

        if verbose:
            print("[magic_denoise] applying conditional shrinkage")
        data = _shrink_small_values(data, beta=beta_shrink, thresh=shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣8️⃣ Numerical safety – enforce non‑negativity and tiny‑value cut‑off
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)
    # Values far below 1 are effectively zero for the Poisson NLL
    data[data < 1e-3] = 0.0

    # ----------------------------------------------------------
    # 1️⃣9️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
