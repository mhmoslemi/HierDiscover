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
    """
    Return column indices of the most variable genes.
    If ``n_hvg`` is None or larger than the number of genes, all genes
    are returned.  The selection is based on variance (a proxy for
    dispersion) computed in the row‑stochastic √‑space.
    """
    n_genes = X_norm.shape[1]
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.arange(n_genes)

    # Variance is cheap and works well after the Anscombe √‑transform.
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
    Returns the approximation and the cumulative variance explained.
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy(), 1.0
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)                # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)          # (n_cells, n_genes)
    np.maximum(X_approx, 0, out=X_approx)          # enforce non‑negativity
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]                   # rows sum to 1 again
    var_explained = svd.explained_variance_ratio_.sum()
    return X_approx, var_explained


def _determine_svd_alpha(var_explained, min_alpha=0.2, max_alpha=0.8):
    """
    Adaptive diffusion‑vs‑low‑rank weight.
    ``var_explained`` ∈ [0, 1].  We shrink the diffusion weight
    (``svd_alpha``) roughly as ``max_alpha * (1 - √var_explained)``.
    The result is clipped to ``[min_alpha, max_alpha]``.
    """
    alpha = max_alpha * (1.0 - np.sqrt(var_explained))
    return np.clip(alpha, min_alpha, max_alpha)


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


def _shrink_small_values_adaptive(X, beta=0.015, quantile=5.0):
    """
    Adaptive version of ``_shrink_small_values``.
    The threshold is set to the given percentile of the positive entries.
    """
    pos = X[X > 0]
    if pos.size == 0:
        thresh = 0.8
    else:
        thresh = np.percentile(pos, quantile)
        # keep a reasonable lower bound – we never want an excessively
        # aggressive cut‑off that would zero‑out real signal.
        thresh = max(thresh, 0.1)
    return _shrink_small_values(X, beta=beta, thresh=thresh)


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
    n_hvg=2000,                     # default: 2 k highly‑variable genes
    beta_shrink=0.015,
    shrink_quantile=5.0,
    blend_alpha=1.0,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_components=None,
    svd_alpha=None,                # ``None`` → adaptive weighting
    multi_scale_weights=(0.3, 0.5, 0.2),
    t_small=None,
    inverse_transform='raw',
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The implementation adds three practical improvements over the
    reference version:
      1. **HVG‑only graph construction** (default ≈ 2 k genes) – more
         reliable neighbourhoods and faster graph building.
      2. **Adaptive low‑rank blending** – diffusion weight
         ``svd_alpha`` is derived from the amount of variance explained
         by the SVD (√‑mapping) instead of a fixed linear rule.
      3. **Adaptive small‑value shrinkage** – the cut‑off for the
         conditional shrinkage is set to the *q*‑th percentile of the
         positive entries (default 5 %).  This pushes spurious tiny
         predictions toward zero, which is essential for a Poisson‑norm
         > 0.97 while also improving log‑space MSE.

    All other steps (Anscombe √‑transform, row‑stochastic normalisation,
    multi‑scale diffusion, gene‑wise proportion scaling and final
    non‑negativity enforcement) are retained because they are crucial
    for achieving a good Poisson loss.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`. Reasonable defaults are set
        automatically.

    n_hvg : int or None, optional (default 2000)
        Number of highly‑variable genes used to construct the cell‑cell
        graph.  ``None`` → use *all* genes.

    beta_shrink, shrink_quantile :
        Parameters for the adaptive shrinkage of tiny positive entries.
        ``shrink_quantile`` is the percentile (0‑100) used to compute the
        threshold.

    blend_alpha : float in [0, 1] (default 1.0)
        Weight of the diffused matrix when blending with the raw
        normalised matrix (``α·diffused + (1‑α)·raw``).  ``1.0`` skips the
        extra blending because the multi‑scale mixture already contains a
        raw component.

    cumulative : bool, default True
        If True use cumulative‑average diffusion for each scale; otherwise
        apply plain matrix powers.

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches
        the original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step (same semantics as the
        original implementation).

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.  If ``None`` a
        heuristic (≈ 4 % of genes, capped at 80) is used.

    svd_alpha : float in [0, 1] or None (default None)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (``svd_alpha·diffused + (1‑svd_alpha)·low‑rank``).
        ``None`` → automatically derived from the variance explained by
        the low‑rank approximation.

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
        knn = max(30, int(0.03 * n_cells))          # moderate neighbourhood
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 4                                        # default diffusion depth
    if decay is None:
        decay = 0.2                                  # locality of the kernel
    if knn_max is None:
        knn_max = knn * 5

    if n_pca is None:
        n_pca = min(50, n_genes)                     # PCA for graph building

    # ----------------------------------------------------------
    # 2️⃣ √‑variance‑stabilising transform (Anscombe)
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 3️⃣ Library‑size normalisation in the √‑space (row‑stochastic)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]          # rows sum to 1

    # keep original per‑cell library size for the inverse transform
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 4️⃣ HVG selection (only for graph construction)
    # ----------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print(f"[magic_denoise] constructing graph with {hvgs.size} HVGs")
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix

    # ----------------------------------------------------------
    # 6️⃣ Multi‑scale diffusion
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
    # 7️⃣ Low‑rank (SVD) regularisation – adaptive blending
    # ----------------------------------------------------------
    if svd_components is None:
        svd_components = max(10,
                             min(80, int(0.04 * n_genes)))   # heuristic

    X_lr, var_explained = _low_rank_approx(X_norm, svd_components, rnd)

    if svd_alpha is None:
        svd_alpha = _determine_svd_alpha(var_explained)
        if verbose:
            print(f"[magic_denoise] adaptive svd_alpha={svd_alpha:.3f} "
                  f"(var_explained={var_explained:.3f})")
    else:
        if verbose:
            print(f"[magic_denoise] user‑provided svd_alpha={svd_alpha}")

    if svd_alpha < 1.0:
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 8️⃣ Optional extra blending with the raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print(f"[magic_denoise] extra blending with raw (α={blend_alpha})")
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣ Inverse √‑transform & (optional) restoration of original library size
    # ----------------------------------------------------------
    # Diffused matrix is still in √‑space and row‑stochastic.
    # Squaring yields a count‑like scale (still multiplied by the per‑cell
    # factor used in the √‑normalisation).
    data = np.square(diffused)

    if inverse_transform == 'raw':
        # Multiply by the original total counts per cell
        data = data * libsize_raw[:, None]
    else:   # 'sqrt' – classic MAGIC behaviour
        data = data * libsize_sqrt[:, None]

    # ----------------------------------------------------------
    # 🔟 Gene‑wise proportion scaling (keeps global gene distribution)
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
    # 1️⃣1️⃣ Adaptive conditional shrinkage of very small values
    # ----------------------------------------------------------
    if beta_shrink is not None and beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying adaptive shrinkage "
                  f"(β={beta_shrink}, quantile={shrink_quantile})")
        data = _shrink_small_values_adaptive(
            data,
            beta=beta_shrink,
            quantile=shrink_quantile,
        )

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
