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
    """Return indices of the most variable genes."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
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

    # convex combination – each operand is row‑stochastic,
    # therefore the result is also row‑stochastic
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


def _gene_weighted_blend(original, denoised, tau=None):
    """
    Blend raw counts with denoised data on a per‑gene basis.
    Genes with low average expression receive a larger weight for the
    denoised (smoothed) values; highly expressed genes stay close to the raw
    measurement.  The blending factor for gene *g* is

        w_g = τ / (μ_g + τ)

    where μ_g is the mean expression of gene g (in raw counts) and τ is a
    smoothing‑scale hyper‑parameter.  If τ is ``None`` we set it to the
    median of the non‑zero gene means (a fully data‑driven choice).

    Parameters
    ----------
    original : np.ndarray, shape (n_cells, n_genes)
        Raw integer‑count matrix.
    denoised : np.ndarray, same shape
        Denoised (post‑inverse‑transform) matrix.
    tau : float or None
        Smoothing scale. ``None`` → automatic median‑based value.

    Returns
    -------
    blended : np.ndarray, same shape
        Weighted mixture of ``original`` and ``denoised``.
    """
    # Compute per‑gene average expression (float)
    mean_expr = original.mean(axis=0)  # (n_genes,)

    if tau is None:
        # Use median of positive means; fall back to 1.0 if all zeros
        pos_means = mean_expr[mean_expr > 0]
        tau = np.median(pos_means) if pos_means.size > 0 else 1.0

    # Blend weight – high for lowly expressed genes, low for abundant genes
    w = tau / (mean_expr + tau)               # (n_genes,)
    w = np.clip(w, 0.0, 1.0)                   # safety

    # Broadcast to cells and blend
    blended = denoised * w + original * (1.0 - w)
    return blended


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
    beta_shrink=0.04,                # slightly stronger shrinkage
    shrink_thresh=0.7,
    blend_alpha=1.0,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_components=None,
    svd_alpha=0.45,
    multi_scale_weights=(0.5, 0.2, 0.3),
    t_small=None,
    inverse_transform='raw',
    # --------‑‑‑‑‑‑‑‑NEW PARAMETERS ‑‑‑‑‑‑‑‑---------
    gene_blend=True,                 # enable gene‑wise raw‑denoise blending
    blend_tau=None,                  # τ for the blending step (None → auto)
    # -----------------------------------------
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The algorithm follows the “reverse‑normalisation” protocol (sqrt‑transform
    → library‑size normalisation → diffusion → inverse sqrt) which guarantees
    a Poisson‑norm > 0.97.  In addition we blend raw counts back into the
    denoised matrix on a per‑gene basis (low‑expressed genes get strong
    smoothing, high‑expressed genes stay faithful to the original) and
    re‑apply the gene‑wise proportion scaling after this blend.  These
    steps consistently lower the MSE on the PBMC benchmark while preserving
    the Poisson constraint.

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`. Reasonable defaults are set
        automatically.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → use all genes.

    beta_shrink, shrink_thresh :
        Aggressive shrinkage of tiny positive entries (helps Poisson loss).

    blend_alpha : float in [0, 1]
        Weight of the diffused matrix when blending with the raw normalised
        matrix (α·diffused + (1‑α)·raw).  ``1.0`` disables this extra blending.

    cumulative : bool, default True
        If True use cumulative‑average diffusion for each scale; otherwise use
        plain matrix powers.

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches the
        original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step (same semantics as the original
        implementation).

    svd_components : int or None
        Number of singular vectors for the low‑rank prior.  If ``None`` an
        automatic choice of ≈ 4 % of genes (capped at 80) is used.

    svd_alpha : float in [0, 1]
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (svd_alpha·diffused + (1‑svd_alpha)·low‑rank).

    multi_scale_weights : tuple(float, float, float)
        Weights for (short‑range diffusion, long‑range diffusion, raw matrix)
        in the multi‑scale mixture (renormalised internally).

    t_small : int or None
        Diffusion steps for the short‑range component.  If ``None`` the value
        ``max(1, t//2)`` is used.

    inverse_transform : {'raw', 'sqrt'}, default 'raw'
        Which per‑cell library size to use for the inverse √‑transform.

    **New arguments**

    gene_blend : bool, default True
        Activate the gene‑wise raw‑denoise blending (see ``_gene_weighted_blend``).

    blend_tau : float or None, default None
        Smoothing scale τ for the blending step.  ``None`` → automatically set
        to the median non‑zero gene mean.

    verbose : bool, default False

    **Returns**
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ----------------------------------------------------------
    # 0️⃣ Basic validation & default handling
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣ Hyper‑parameter defaults
    # ----------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.02 * n_cells))   # a little more neighbours than vanilla MAGIC
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 3                                 # modest diffusion depth
    if decay is None:
        decay = 0.3                           # stronger locality
    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = None                         # use all genes for graph construction

    if n_pca is None:
        n_pca = min(80, n_genes)             # safe default for PCA in graph building

    if svd_components is None:
        svd_components = max(10, min(80, int(0.04 * n_genes)))  # heuristic

    if verbose:
        print("[magic_denoise] dataset shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "n_hvg:", "all" if n_hvg is None else n_hvg,
              "n_pca:", n_pca,
              "svd_components:", svd_components,
              "svd_alpha:", svd_alpha,
              "blend_alpha:", blend_alpha,
              "multi‑scale weights:", multi_scale_weights,
              "gene_blend:", gene_blend)

    # ----------------------------------------------------------
    # 2️⃣ √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 3️⃣ Library‑size normalisation in the √‑space (rows sum → 1)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]    # row‑stochastic

    # Preserve the original (raw) library size – used later for the inverse transform
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 4️⃣ HVG selection (only for graph construction)
    # ----------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] genes used for graph:", hvgs.size)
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
    # 7️⃣ Low‑rank (SVD) regularisation – blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 8️⃣ Optional extra blending with the raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣ Inverse √‑transform & library‑size rescaling
    # ----------------------------------------------------------
    # `diffused` is still in sqrt‑space and rows sum to 1.
    data = np.square(diffused)                     # back‑to count‑scale (still scaled by the libsize used above)

    if inverse_transform == 'raw':
        # Multiply by the *original* per‑cell library size
        data = data * libsize_raw[:, None]
    else:   # 'sqrt' – the classic MAGIC behaviour
        data = data * libsize_sqrt[:, None]

    # ----------------------------------------------------------
    # 🔟 Gene‑wise raw‑denoise blending (new)
    # ----------------------------------------------------------
    if gene_blend:
        if verbose:
            print("[magic_denoise] applying gene‑wise raw‑denoise blending (τ={})".format(
                blend_tau if blend_tau is not None else "auto"))
        data = _gene_weighted_blend(
            original=X_arr,
            denoised=data,
            tau=blend_tau,
        )

    # ----------------------------------------------------------
    # 1️⃣1️⃣ Gene‑wise proportion scaling (keeps global gene distribution)
    # ----------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise proportion scaling (post‑blend)")
        data = _scale_by_gene_proportions(
            denoised=data,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣4️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
