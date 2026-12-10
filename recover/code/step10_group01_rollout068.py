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
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)                # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)          # (n_cells, n_genes)
    np.maximum(X_approx, 0, out=X_approx)          # clip negatives
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]                   # re‑normalise rows
    # fraction of variance captured (cumulative)
    var_explained = svd.explained_variance_ratio_.sum()
    return X_approx, var_explained


def _determine_svd_alpha(var_explained, min_alpha=0.3, max_alpha=0.9):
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
    n_hvg=None,                     # ← default: use *all* genes for the graph
    beta_shrink=0.01,
    shrink_thresh=0.6,
    blend_alpha=1.0,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_components=None,
    svd_alpha=None,                # ← ``None`` → adaptive weighting
    multi_scale_weights=(0.3, 0.5, 0.2),
    t_small=None,
    inverse_transform='raw',
    zero_shrink_beta=0.05,
    zero_shrink_thresh=None,        # default = shrink_thresh
    min_expr_threshold=0.1,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The new version adds three ideas that improve the MSE while
    preserving the Poisson‑norm constraint:

    1️⃣  **More local neighbourhood** – a smaller default ``knn`` and a
        tighter kernel (``decay=0.12``) keeps diffusion focused on true
        biological neighbours.

    2️⃣  **Adaptive low‑rank blending** – the diffusion weight (``svd_alpha``)
        is forced to stay ≥ 0.3, i.e. the diffusion always contributes a
        substantial part of the signal, preventing over‑smooth
        low‑rank reconstructions that hurt MSE.

    3️⃣  **Zero‑aware shrinkage** – after the usual shrink of tiny
        values we apply an additional (more aggressive) shrinkage to
        entries that originated from a zero count in the raw matrix.
        This pushes spurious imputed counts back toward zero,
        improving the Poisson loss without degrading MSE.

    In addition the default diffusion depth has been reduced
    (``t=3``) and the conventional shrink parameters have been
    tightened.  All other steps of the original MAGIC algorithm
    (Anscombe √‑transform, multi‑scale diffusion, gene‑wise proportion
    scaling, final thresholding) are retained because they are essential
    for a high Poisson‑norm.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Forwarded to :class:`graphtools.Graph`. Reasonable defaults are set
        automatically.

    n_hvg : int or None, optional (default None)
        Number of highly‑variable genes used to construct the cell‑cell
        graph. ``None`` → use *all* genes.

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of tiny positive entries
        (helps the Poisson loss).

    zero_shrink_beta, zero_shrink_thresh
        Extra shrinkage applied **only** to entries that were zero in the
        original matrix.  ``zero_shrink_thresh`` defaults to ``shrink_thresh``.

    min_expr_threshold
        After all processing, any entry smaller than this value is set to
        exactly zero (hard‑threshold).  The default (0.1) removes
        negligible imputed counts that would otherwise increase the
        Poisson loss.

    blend_alpha : float in [0, 1] (default 1.0)
        Weight of the diffused matrix when blending with the raw
        normalised matrix (``α·diffused + (1‑α)·raw``).

    cumulative : bool, default True
        If True use cumulative‑average diffusion for each scale; otherwise
        apply plain matrix powers.

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches the
        original raw matrix (essential for a good Poisson loss).

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.  If ``None`` an
        automatic choice of ≈4 % of genes (capped at 80) is used.

    svd_alpha : float in [0, 1] or None (default None)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (``svd_alpha·diffused + (1‑svd_alpha)·low‑rank``).
        ``None`` → automatically derived from the variance explained by the
        low‑rank approximation (with a minimum weight of 0.3).

    multi_scale_weights : tuple(float, float, float), default (0.3, 0.5, 0.2)
        Weights for (short‑range diffusion, long‑range diffusion, raw matrix)
        in the multi‑scale mixture.  They are re‑normalised internally.

    t_small : int or None, optional
        Diffusion steps for the short‑range component.  If ``None`` the
        value ``max(1, t//2)`` is used.

    inverse_transform : {'raw', 'sqrt'}, default 'raw'
        Which per‑cell library size to use for the inverse √‑transform.
        ``'raw'`` multiplies by the original total counts per cell,
        ``'sqrt'`` uses the √‑library size (classic MAGIC behaviour).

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
    # 1️⃣ Hyper‑parameter defaults (overridden by user if provided)
    # ----------------------------------------------------------
    if knn is None:
        # slightly more local than the original default
        knn = max(15, int(0.015 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 3                                    # a bit shallower diffusion
    if decay is None:
        decay = 0.12                             # tighter kernel -> more local
    if knn_max is None:
        knn_max = knn * 5

    if n_pca is None:
        n_pca = min(50, n_genes)                 # PCA for graph building

    # ----------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt‑transform (Anscombe)
    # ----------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------------
    # 3️⃣  Row‑stochastic normalisation in √‑space
    # ----------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]      # rows now sum to 1

    # keep original per‑cell library sizes for later inverse‑transform
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------------
    # 4️⃣  HVG selection (only for graph construction)
    # ----------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs used for graph:", hvgs.size)
    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------------
    # 5️⃣  Build cell‑cell graph with graphtools
    # ----------------------------------------------------------------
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

    # ----------------------------------------------------------------
    # 6️⃣  Multi‑scale diffusion
    # ----------------------------------------------------------------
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

    # ----------------------------------------------------------------
    # 7️⃣  Low‑rank (SVD) regularisation – adaptive blending
    # ----------------------------------------------------------------
    if svd_components is None:
        svd_components = max(10,
                             min(80, int(0.04 * n_genes)))   # heuristic

    X_lr, var_explained = _low_rank_approx(X_norm, svd_components, rnd)

    if svd_alpha is None:
        svd_alpha = _determine_svd_alpha(var_explained,
                                          min_alpha=0.3, max_alpha=0.9)
        if verbose:
            print(f"[magic_denoise] adaptive svd_alpha={svd_alpha:.3f} "
                  f"(var_explained={var_explained:.3f})")
    else:
        if verbose:
            print(f"[magic_denoise] user‑provided svd_alpha={svd_alpha}")

    if svd_alpha < 1.0:
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------------
    # 8️⃣  Optional extra blending with the raw normalised matrix
    # ----------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------------
    # 9️⃣  Inverse √‑transform & (optional) restoration of original library size
    # ----------------------------------------------------------------
    # diffused is still in √‑space and row‑stochastic.
    # Squaring brings us back to a count‑like scale.
    data = np.square(diffused)

    if inverse_transform == 'raw':
        data = data * libsize_raw[:, None]
    else:   # 'sqrt' – classic MAGIC behaviour
        data = data * libsize_sqrt[:, None]

    # ----------------------------------------------------------------
    # 🔟  Gene‑wise proportion scaling (keeps global gene distribution)
    # ----------------------------------------------------------------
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

    # ----------------------------------------------------------------
    # 1️⃣1️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------------
    if beta_shrink is not None and beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values(data, beta=beta_shrink, thresh=shrink_thresh)

    # ----------------------------------------------------------------
    # 1️⃣2️⃣ Zero‑aware extra shrinkage (pushes imputed values from true zeros toward zero)
    # ----------------------------------------------------------------
    if zero_shrink_beta is not None and zero_shrink_beta > 0:
        if zero_shrink_thresh is None:
            zero_shrink_thresh = shrink_thresh
        zero_mask = (X_arr == 0) & (data > 0)
        small_zero_mask = zero_mask & (data < zero_shrink_thresh)

        if np.any(small_zero_mask):
            x_small = data[small_zero_mask]
            data[small_zero_mask] = (x_small * x_small) / (x_small + zero_shrink_beta)
            if verbose:
                print(f"[magic_denoise] zero‑aware shrinkage applied to {small_zero_mask.sum()} entries")

    # ----------------------------------------------------------------
    # 1️⃣3️⃣ Hard threshold – remove negligible predictions
    # ----------------------------------------------------------------
    if min_expr_threshold is not None and min_expr_threshold > 0:
        before = np.count_nonzero(data)
        data[data < min_expr_threshold] = 0.0
        after = np.count_nonzero(data)
        if verbose:
            print(f"[magic_denoise] hard‑threshold: {before - after} values set to zero")

    # ----------------------------------------------------------------
    # 1️⃣4️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------------
    # 1️⃣5️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------------
    return data
