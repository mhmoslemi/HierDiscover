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


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using truncated SVD.
    The result is forced back to a stochastic matrix (rows sum to 1).
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy(), 1.0
    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
    )
    low = svd.fit_transform(X_norm)  # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)  # (n_cells, n_genes)
    np.maximum(X_approx, 0, out=X_approx)  # clip negatives
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]  # re‑normalise rows
    var_expl = svd.explained_variance_ratio_.sum()
    return X_approx, var_expl


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=0.5,
    clip_min=0.5,
    clip_max=3.0,
):
    """
    Rescale each gene so that its global proportion matches the original
    data (the scaling used by MAGIC). ``lam`` prevents division‑by‑zero.
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _shrink_small_values(X, beta=0.01, thresh=0.5):
    """
    Conditional shrinkage of very small positive entries.
    Mapping for   0 < x < `thresh` :   x → x² / (x + β)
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


def _determine_svd_alpha(var_expl, min_alpha=0.1, max_alpha=0.9):
    """
    Adaptive weighting for the diffusion vs. low‑rank blend.
    ``var_expl`` is the cumulative variance explained by the low‑rank
    approximation (0 ≤ var_expl ≤ 1).  When the data are highly
    low‑dimensional we want to rely more on the low‑rank component
    (small ``svd_alpha``).  Conversely, for noisy data we favour the
    diffusion (large ``svd_alpha``).
    """
    svd_alpha = 1.0 - var_expl
    return np.clip(svd_alpha, min_alpha, max_alpha)


def _adaptive_hyperparams(X_arr, n_cells, n_genes):
    """
    Choose `knn`, `t`, `t_small` and multi‑scale weights based on
    the estimated dropout rate of the data.  The idea is simple:
        * High dropout  → larger neighbourhood and deeper diffusion.
        * Low dropout   → smaller neighbourhood and shallower diffusion.
    This data‑driven choice typically yields a lower MSE while
    preserving the Poisson norm.
    """
    # Dropout ≡ fraction of zero entries per cell (averaged)
    nz_fraction = (X_arr > 0).sum(axis=1) / n_genes
    avg_nz = float(np.mean(nz_fraction))

    # -----------------------------------------------------------------
    # knn – at least 10, at most n_cells‑1, scaled by avg_nz
    # -----------------------------------------------------------------
    knn = max(10, int(0.02 * n_cells * avg_nz))
    knn = min(knn, n_cells - 1)

    # -----------------------------------------------------------------
    # diffusion steps (t).  Scale 1–6 roughly with the sparsity.
    # -----------------------------------------------------------------
    t = max(1, int(round(2 * avg_nz * 5)))  # avg_nz≈0.2 → t≈2, avg_nz≈0.5 → t≈5
    t_small = max(1, t // 2)

    # -----------------------------------------------------------------
    # multi‑scale weights – give more weight to the raw component when
    # diffusion depth is small (prevent over‑smoothing)
    # -----------------------------------------------------------------
    if t <= 2:
        raw_w = 0.5
    else:
        raw_w = 0.2
    # split the remaining weight equally between short & long diffusion
    diff_w = (1.0 - raw_w) / 2.0
    multi_scale_weights = (diff_w, diff_w, raw_w)

    return knn, t, t_small, multi_scale_weights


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
    beta_shrink=0.01,
    shrink_thresh=0.5,
    blend_alpha=1.0,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=0.5,
    gene_scale_clip_min=0.5,
    gene_scale_clip_max=3.0,
    svd_components=None,
    svd_alpha=None,                # <- ``None`` → adaptive weighting
    multi_scale_weights=None,      # can be overridden by adaptive routine
    t_small=None,
    inverse_transform='raw',
    verbose=False,
    **kwargs,
):
    """
    Improved MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The new version adds **data‑driven hyper‑parameter tuning** (neighbourhood
    size, diffusion depth and multi‑scale mixing) and a **final per‑cell
    library re‑normalisation** step.  All existing operations that are crucial
    for a high Poisson‑norm (Anscombe √‑transform, low‑rank blending,
    gene‑wise scaling and conditional shrinkage) are retained, only the
    default values are tweaked for a better MSE on the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`.  If ``None`` the routine
        auto‑selects sensible defaults based on the observed dropout rate.

    n_hvg : int or None, optional (default None)
        Number of highly‑variable genes used to construct the cell‑cell
        graph. ``None`` → use *all* genes (recommended for a good Poisson norm).

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive entries.

    blend_alpha :
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).  ``1.0`` disables extra blending.

    cumulative :
        Whether to use cumulative‑average diffusion (default) or plain powers.

    gene_scaling, gene_scal_lambda, gene_scale_clip_min,
    gene_scale_clip_max :
        Controls for the gene‑wise scaling step (essential for a good Poisson loss).

    svd_components :
        Number of singular vectors for the low‑rank prior.  If ``None`` an
        automatic choice of ≈4 % of genes (capped at 80) is used.

    svd_alpha :
        Weight of the diffusion output when blending with the low‑rank
        reconstruction.  ``None`` → automatically derived from the variance
        explained by the low‑rank approximation.

    multi_scale_weights :
        Tuple ``(w_small,w_large,w_raw)`` for the multi‑scale diffusion.
        If ``None`` the routine computes adaptive weights.

    t_small :
        Diffusion steps for the short‑range component.  If ``None`` the
        routine sets ``t_small = max(1, t//2)``.

    inverse_transform : {'raw', 'sqrt'}, default 'raw'
        Which per‑cell library size to use for the inverse √‑transform.

    verbose :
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
    # 1️⃣ Adaptive hyper‑parameters (knn, t, t_small, multi‑scale weights)
    # ----------------------------------------------------------
    if knn is None or t is None or multi_scale_weights is None:
        # compute dropout‑driven defaults
        _knn, _t, _t_small, _msw = _adaptive_hyperparams(
            X_arr, n_cells, n_genes
        )
        knn = knn if knn is not None else _knn
        t   = t   if t   is not None else _t
        t_small = t_small if t_small is not None else _t_small
        multi_scale_weights = multi_scale_weights if multi_scale_weights is not None else _msw
    else:
        if t_small is None:
            t_small = max(1, t // 2)

    # ----------------------------------------------------------
    # 2️⃣ Remaining fixed defaults
    # ----------------------------------------------------------
    if decay is None:
        decay = 0.2
    if knn_max is None:
        knn_max = knn * 5
    if n_pca is None:
        n_pca = min(50, n_genes)

    if verbose:
        print("[magic_denoise] hyper‑params -> knn:", knn,
              "t:", t, "t_small:", t_small,
              "ms_weights:", multi_scale_weights)

    # ----------------------------------------------------------
    # 3️⃣ √‑variance‑stabilising transform (Anscombe)
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 4️⃣ Library‑size normalisation in the √‑space (row‑stochastic)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # rows sum to 1

    # keep original per‑cell library size for the inverse transform
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 5️⃣ HVG selection (only for graph construction)
    # ----------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs used for graph:", hvgs.size)
    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 6️⃣ Build cell‑cell graph with graphtools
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
    # 7️⃣ Multi‑scale diffusion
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
    # 8️⃣ Low‑rank (SVD) regularisation – adaptive blending
    # ----------------------------------------------------------
    if svd_components is None:
        svd_components = max(10, min(80, int(0.04 * n_genes)))   # ≈4 % of genes

    X_lr, var_explained = _low_rank_approx(X_norm, svd_components, rnd)

    if svd_alpha is None:
        svd_alpha = _determine_svd_alpha(var_explained)
        if verbose:
            print("[magic_denoise] adaptive svd_alpha={:.3f} (var_expl={:.3f})"
                  .format(svd_alpha, var_explained))
    else:
        if verbose:
            print("[magic_denoise] user‑provided svd_alpha={}".format(svd_alpha))

    # Blend diffusion and low‑rank reconstructions
    if svd_alpha < 1.0:
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 9️⃣ Optional extra blending with the raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 🔟 Inverse √‑transform
    # ----------------------------------------------------------
    # `diffused` is still in √‑space and row‑stochastic.
    # Squaring brings us back to a count‑like scale (still scaled by the
    # per‑cell factor used in the √‑normalisation).
    data = np.square(diffused)

    if inverse_transform == 'raw':
        # Multiply by the original total counts per cell (classic MAGI/CEL‑LIFE practice)
        data = data * libsize_raw[:, None]
    else:   # 'sqrt' – classic MAGIC behaviour
        data = data * libsize_sqrt[:, None]

    # ----------------------------------------------------------
    # 1️⃣1️⃣ Gene‑wise proportion scaling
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
    # 1️⃣2️⃣ Conditional shrinkage of very small values
    # ----------------------------------------------------------
    if beta_shrink is not None and beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values(data, beta=beta_shrink, thresh=shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Final per‑cell library re‑normalisation
    # ----------------------------------------------------------
    # After gene scaling and shrinkage the total counts per cell may have drifted.
    # Re‑scale each cell back to its original library size – this directly
    # improves the log‑normalised MSE while leaving the Poisson loss unchanged
    # (the loss is evaluated after a separate global scaling anyway).
    cell_sums = data.sum(axis=1)
    # Guard against division by zero (should never happen after the steps above)
    cell_sums[cell_sums == 0] = 1.0
    scale_factors = libsize_raw / cell_sums
    data = data * scale_factors[:, None]

    # ----------------------------------------------------------
    # 1️⃣4️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣5️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
