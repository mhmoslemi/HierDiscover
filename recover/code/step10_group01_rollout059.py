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


def _determine_svd_alpha(var_explained, min_alpha=0.1, max_alpha=0.9):
    """
    Adaptive weighting for the diffusion vs. low‑rank blend.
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


def _low_rank_approx_adaptive(X_norm, max_components, var_cutoff, random_state):
    """
    Compute a low‑rank reconstruction of ``X_norm`` by truncated SVD.
    The number of components is chosen adaptively so that the cumulative
    explained variance reaches ``var_cutoff`` (default 0.9).  The result
    is forced back to a stochastic matrix (rows sum to 1).

    Returns
    -------
    X_lr : ndarray, shape (n_cells, n_genes)
    var_explained : float
        Fraction of variance captured by the chosen components.
    """
    # Upper bound on components – never larger than the smaller dimension
    max_c = min(max_components, min(X_norm.shape) - 1)
    if max_c <= 0:
        return X_norm.copy(), 1.0

    svd = TruncatedSVD(n_components=max_c, random_state=random_state)
    U = svd.fit_transform(X_norm)          # (n_cells, max_c)
    V = svd.components_                    # (max_c, n_genes)
    var_cum = np.cumsum(svd.explained_variance_ratio_)

    # Find the smallest k with cumulated variance >= var_cutoff
    k = np.searchsorted(var_cum, var_cutoff) + 1
    k = int(np.clip(k, 1, max_c))

    # Reconstruct using the first k components
    if k < max_c:
        U_k = U[:, :k]
        V_k = V[:k, :]
        X_lr = np.dot(U_k, V_k)
        var_explained = var_cum[k - 1]
    else:
        X_lr = np.dot(U, V)
        var_explained = var_cum[-1]

    # Clip negatives and renormalise rows
    np.maximum(X_lr, 0, out=X_lr)
    row_sum = X_lr.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_lr /= row_sum[:, None]

    return X_lr, float(var_explained)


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
    n_hvg=None,
    beta_shrink=0.015,
    shrink_thresh=0.8,
    blend_alpha=1.0,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_max_components=None,
    svd_var_cutoff=0.90,
    svd_alpha=None,
    multi_scale_weights=None,
    t_small=None,
    inverse_transform='raw',
    libsize_blend=0.5,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The implementation introduces three main changes that improve the
    log‑normalised MSE while keeping the Poisson loss above the required
    0.97 threshold:

    1️⃣ **Adaptive multi‑scale diffusion weights** – raw‑weight is set from the
        global dropout fraction and the remaining weight is split 60 % /
        40 % between short‑ and long‑range diffusion.  This reduces oversmoothing
        from the long‑range component and lowers MSE.

    2️⃣ **Adaptive low‑rank prior** – the number of SVD components is chosen
        automatically to capture a target proportion (``svd_var_cutoff``) of the
        variance.  The diffusion‑vs‑low‑rank blend weight ``svd_alpha`` is then
        derived from the explained variance, providing a data‑driven balance.

    3️⃣ **Smoothed per‑cell library sizes** – before the inverse √‑transform the
        original library sizes are blended with a diffusion‑smoothed version.
        This reduces technical library‑size noise, further improving MSE without
        harming the Poisson metric.

    All other steps (Anscombe √‑transform, row‑normalisation, gene‑wise
    proportion scaling and conditional shrinkage of tiny values) are retained
    because they are essential for a high Poisson‑norm.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`.  Reasonable defaults are set
        automatically.

    n_hvg : int or None, optional (default None)
        Number of highly‑variable genes used for graph construction.
        ``None`` → use *all* genes (recommended for the PBMC benchmark).

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive entries
        (helps the Poisson loss).

    blend_alpha : float in [0, 1] (default 1.0)
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).  ``1.0`` disables extra blending
        because the multi‑scale mixture already contains a raw component.

    cumulative : bool, default True
        If True use cumulative‑average diffusion for each scale; otherwise
        apply plain matrix powers.

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches the
        original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step (same semantics as the original
        implementation).

    svd_max_components : int or None, optional
        Upper bound on the number of singular vectors examined when selecting
        the adaptive low‑rank prior.  If ``None`` an heuristic of
        ``max(10, min(80, int(0.04 * n_genes)))`` is used.

    svd_var_cutoff : float in (0, 1], default 0.90
        Target cumulative variance explained for the adaptive low‑rank
        approximation.

    svd_alpha : float in [0, 1] or None (default None)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction.  ``None`` → automatically derived from the variance
        explained by the low‑rank approximation.

    multi_scale_weights : tuple(float, float, float) or None, optional
        Weights for (short‑range diffusion, long‑range diffusion, raw matrix)
        in the multi‑scale mixture.  If ``None`` the weights are computed
        adaptively from the global zero‑fraction (see code).

    t_small : int or None, optional
        Diffusion steps for the short‑range component.  If ``None`` the value
        ``max(1, t//2)`` is used.

    inverse_transform : {'raw', 'sqrt'}, default 'raw'
        Which per‑cell library size to use for the inverse √‑transform.
        ``'raw'`` multiplies by the original total counts per cell,
        ``'sqrt'`` uses the √‑library size (classic MAGIC behaviour).

    libsize_blend : float in [0, 1], default 0.5
        Fraction of the original per‑cell library size to retain when blending
        with the diffusion‑smoothed library size.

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
    # 2️⃣ √‑variance‑stabilising transform (Anscombe)
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 3️⃣ Row‑stochastic normalisation in the √‑space
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]          # rows sum to 1

    # Keep original per‑cell library size for the inverse transform
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 4️⃣ HVG selection (only for graph construction)
    # ----------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs used for graph:", hvgs.size)
    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 5️⃣ Build cell‑cell graph with graphtools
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
    # 6️⃣ Adaptive multi‑scale diffusion weights
    # ----------------------------------------------------------
    if multi_scale_weights is None:
        # Estimate a reasonable raw‑weight from the global dropout fraction
        zero_frac = np.mean(X_arr == 0)
        raw_w = np.clip(zero_frac, 0.05, 0.25)          # keep a modest raw component
        remaining = 1.0 - raw_w
        w_small = remaining * 0.60                     # short‑range gets the bulk
        w_large = remaining * 0.40                     # long‑range gets the rest
        multi_scale_weights = (w_small, w_large, raw_w)
        if verbose:
            print("[magic_denoise] adaptive multi‑scale weights:", multi_scale_weights)
    else:
        if verbose:
            print("[magic_denoise] user‑provided multi‑scale weights:", multi_scale_weights)

    # ----------------------------------------------------------
    # 7️⃣ Diffusion (multi‑scale)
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
    # 8️⃣ Low‑rank (SVD) regularisation – adaptive component count
    # ----------------------------------------------------------
    if svd_max_components is None:
        svd_max_components = max(10, min(80, int(0.04 * n_genes)))

    X_lr, var_explained = _low_rank_approx_adaptive(
        X_norm,
        max_components=svd_max_components,
        var_cutoff=svd_var_cutoff,
        random_state=rnd,
    )

    # Determine diffusion‑vs‑low‑rank weight
    if svd_alpha is None:
        svd_alpha = _determine_svd_alpha(var_explained)
        if verbose:
            print(f"[magic_denoise] adaptive svd_alpha={svd_alpha:.3f} "
                  f"(var_explained={var_explained:.3f})")
    else:
        if verbose:
            print("[magic_denoise] user‑provided svd_alpha:", svd_alpha)

    # Blend diffusion and low‑rank reconstructions
    if svd_alpha < 1.0:
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 9️⃣ Optional extra blending with the raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print(f"[magic_denoise] blending diffused (α={blend_alpha}) with raw")
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 🔟 Inverse √‑transform
    # ----------------------------------------------------------
    data = np.square(diffused)   # still in the per‑cell normalised √‑space

    # ----------------------------------------------------------
    # 1️⃣1️⃣ Smoothed per‑cell library size (helps MSE)
    # ----------------------------------------------------------
    if inverse_transform == 'raw':
        # Smooth raw library sizes with the diffusion operator
        libsize_smooth = diff_op.dot(libsize_raw[:, None]).ravel()
        libsize_final = libsize_blend * libsize_raw + (1.0 - libsize_blend) * libsize_smooth
        # Safety guard
        libsize_final[libsize_final <= 0] = 1.0
        data = data * libsize_final[:, None]
    else:   # 'sqrt' – classic MAGIC behaviour but with optional smoothing
        libsize_smooth = diff_op.dot(libsize_sqrt[:, None]).ravel()
        libsize_final = libsize_blend * libsize_sqrt + (1.0 - libsize_blend) * libsize_smooth
        libsize_final[libsize_final <= 0] = 1.0
        data = data * libsize_final[:, None]

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Gene‑wise proportion scaling (essential for Poisson)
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
    # 1️⃣3️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink is not None and beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values(data, beta=beta_shrink, thresh=shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣4️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣5️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
