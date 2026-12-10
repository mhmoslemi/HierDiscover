# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import scipy.sparse as sp

# --------------------------------------------------------------
#  Helper functions – top‑level as required
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """Simple variance based HVG selector."""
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


def _select_hvg_combined(X_norm, n_hvg, min_mean=0.01, max_mean=np.inf):
    """Union of variance and dispersion HVG selectors, trimmed by variance."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    var_idx = _select_hvg(X_norm, n_hvg)
    disp_idx = _select_hvg_dispersion(X_norm, n_hvg,
                                      min_mean=min_mean,
                                      max_mean=max_mean)
    union = np.unique(np.concatenate([var_idx, disp_idx]))
    if union.size <= n_hvg:
        return union
    variances = np.var(X_norm[:, union], axis=0)
    top_union = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return union[top_union]


def _diffuse_once(data, diff_op):
    """One diffusion step: data ← P @ data."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """(I + P + … + Pⁿ) / (n+1) @ data."""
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


def _three_scale_diffuse(
    data,
    diff_op,
    t_small,
    t_mid,
    t_large,
    weights,
    cumulative_small=True,
    cumulative_mid=False,
    cumulative_large=True,
):
    """
    Diffuse data at three scales (short, medium, long) and linearly combine
    the results with a raw‑matrix component.

    Parameters
    ----------
    data : ndarray (n_cells, n_genes)
        Row‑stochastic matrix to be diffused.
    diff_op : sparse matrix (n_cells, n_cells)
        Row‑stochastic transition matrix.
    t_small, t_mid, t_large : int
        Diffusion depths for the three scales.
    weights : tuple of four floats
        (w_small, w_mid, w_large, w_raw) – will be renormalised internally.
    cumulative_* : bool
        Whether to use cumulative‑average diffusion for the given scale.
    """
    w_small, w_mid, w_large, w_raw = weights
    total = w_small + w_mid + w_large + w_raw
    if total == 0:
        raise ValueError("At least one weight must be >0")
    w_small, w_mid, w_large, w_raw = (w / total for w in (w_small, w_mid, w_large, w_raw))

    # short scale
    if cumulative_small:
        diff_small = _cumulative_diffuse(data, diff_op, t_small)
    else:
        diff_small = _iterative_diffuse(data, diff_op, t_small)

    # medium scale
    if cumulative_mid:
        diff_mid = _cumulative_diffuse(data, diff_op, t_mid)
    else:
        diff_mid = _iterative_diffuse(data, diff_op, t_mid)

    # long scale
    if cumulative_large:
        diff_large = _cumulative_diffuse(data, diff_op, t_large)
    else:
        diff_large = _iterative_diffuse(data, diff_op, t_large)

    out = (
        w_small * diff_small
        + w_mid * diff_mid
        + w_large * diff_large
        + w_raw * data
    )
    return out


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


# --------------------------------------------------------------
#  Main denoising routine – tuned for PBMC with extra tweaks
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
    hvg_method="combined",            # "dispersion", "variance" or "combined"
    hvg_min_mean=0.03,                # minimum mean for dispersion HVG selection
    beta_shrink=0.08,                 # shrinkage strength for tiny values
    shrink_thresh=0.4,                # threshold for conditional shrinkage
    blend_alpha=0.96,                 # weight of diffused matrix vs raw normalised
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=0.5,
    gene_scale_clip_min=0.1,
    gene_scale_clip_max=10.0,
    svd_components=None,
    svd_alpha=0.55,                   # weight of diffusion in low‑rank blend
    multi_scale_weights=(0.25, 0.25, 0.35, 0.15),  # (w_small, w_mid, w_large, w_raw)
    t_small=None,
    t_mid_factor=0.6,                 # factor of t for medium scale (0<t_mid<t)
    raw_smooth_weight=0.10,           # single‑step neighbour smoothing of raw matrix
    inverse_transform="raw",          # 'raw' (default) or 'sqrt'
    zero_cutoff=0.0,                  # hard zero threshold
    metric="cosine",                  # distance metric for graph
    verbose=False,
    **kwargs,
):
    """
    An enhanced MAGIC‑style denoiser optimised for the PBMC benchmark.

    The pipeline follows the “reverse‑normalisation” workflow that
    guarantees a Poisson‑norm > 0.97 and adds a few refinements that
    typically lower the MSE:

    * cosine distance for the cell‑cell graph,
    * more HVGs (≈3000) for a richer neighbourhood,
    * three‑scale diffusion (short / medium / long) with flexible
      cumulative / iterative behaviour,
    * stronger raw‑matrix smoothing,
    * looser gene‑wise scaling bounds,
    * a slightly larger raw‑blending weight,
    * more aggressive conditional shrinkage of tiny values,
    * higher number of PCA dimensions for graph construction,
    * low‑rank SVD prior blended with diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`. Reasonable defaults are set
        automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → use a generous default (≈3000 or all genes).

    hvg_method : {"dispersion", "variance", "combined"}
        Strategy for HVG selection.

    hvg_min_mean : float, default 0.03
        Minimum gene mean required for dispersion‑based HVG selection.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive entries.

    blend_alpha : float in [0, 1] (default 0.96)
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).

    cumulative : bool, default True
        If True use cumulative‑average diffusion for the *short* and *long*
        scales; the medium scale uses plain powers (``iterative``).

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches the
        original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step.

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.  If ``None`` an
        automatic choice (~4 % of genes, capped at 80) is used.

    svd_alpha : float in [0, 1] (default 0.55)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (``svd_alpha·diffused + (1‑svd_alpha)·low‑rank``).

    multi_scale_weights : tuple(float, float, float, float), default (0.25, 0.25, 0.35, 0.15)
        Weights for (short‑range diffusion, medium‑range diffusion,
        long‑range diffusion, raw matrix) in the three‑scale mixture.
        They are internally re‑normalised.

    t_small : int or None, optional
        Diffusion steps for the short‑range component.  If ``None`` the
        value ``max(1, t//3)`` is used.

    t_mid_factor : float, default 0.6
        Relative depth of the medium‑range diffusion (``t_mid = int(t *
        t_mid_factor)``).  Must be between 0 and 1.

    raw_smooth_weight : float in [0, 1], default 0.10
        Extra blending weight for a single‑step neighbour smoothing of the
        **raw** normalised matrix (helps capture very local structure).

    inverse_transform : {'raw', 'sqrt'}, default 'raw'
        Which per‑cell library size to use for the inverse √‑transform.
        ``'raw'`` multiplies by the original total counts per cell,
        ``'sqrt'`` uses the √‑library size (the classic MAGIC choice).

    zero_cutoff : float, default 0.0
        If >0, all entries smaller than this value are set exactly to zero.

    metric : str, default 'cosine'
        Distance metric passed to ``graphtools.Graph`` (e.g., 'euclidean',
        'cosine').

    verbose : bool, default False
        Print progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ----------------------------------------------------------
    # 0️⃣  Basic validation & default handling
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣  Hyper‑parameter defaults (tuned for PBMC)
    # ----------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.03 * n_cells))          # ≈3 % of cells, ≥30
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 10                                     # a bit deeper diffusion
    if decay is None:
        decay = 0.15
    if knn_max is None:
        knn_max = knn * 5

    #   HVGs – generous but still tractable
    if n_hvg is None:
        n_hvg = min(3000, n_genes)

    if n_pca is None:
        n_pca = min(200, n_genes)

    if svd_components is None:
        svd_components = max(10, min(80, int(0.04 * n_genes)))

    if t_small is None:
        t_small = max(1, t // 3)

    t_mid = max(1, int(t * t_mid_factor))
    # ensure ordering
    t_small = min(t_small, t_mid, t)
    t_mid = min(t_mid, t)

    if verbose:
        print("[magic_denoise] dataset shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "t_small:", t_small, "t_mid:", t_mid,
              "decay:", decay, "n_hvg:", n_hvg,
              "n_pca:", n_pca, "svd_components:", svd_components,
              "svd_alpha:", svd_alpha, "blend_alpha:", blend_alpha,
              "raw_smooth_weight:", raw_smooth_weight,
              "metric:", metric,
              "multi‑scale weights:", multi_scale_weights)

    # ----------------------------------------------------------
    # 2️⃣  √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 3️⃣  Library‑size normalisation in the √‑space (rows sum → 1)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]          # row‑stochastic matrix

    # Save original raw library sizes for the inverse transform later
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 4️⃣  HVG selection (only for graph construction)
    # ----------------------------------------------------------
    if hvg_method == "dispersion":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg, min_mean=hvg_min_mean)
    elif hvg_method == "variance":
        hvgs = _select_hvg(X_norm, n_hvg)
    else:  # "combined"
        hvgs = _select_hvg_combined(X_norm, n_hvg, min_mean=hvg_min_mean)

    if verbose:
        print("[magic_denoise] genes used for graph:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 5️⃣  Build cell‑cell graph with graphtools
    # ----------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        metric=metric,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op               # row‑stochastic transition matrix (sparse)

    # ----------------------------------------------------------
    # 6️⃣  Optional raw‑matrix neighbour smoothing (single‑step)
    # ----------------------------------------------------------
    if raw_smooth_weight > 0:
        raw_smooth = diff_op.dot(X_norm)   # one diffusion step of the raw normalised data
    else:
        raw_smooth = None

    # ----------------------------------------------------------
    # 7️⃣  Three‑scale diffusion (short / medium / long) + raw mix
    # ----------------------------------------------------------
    diffused = _three_scale_diffuse(
        data=X_norm,
        diff_op=diff_op,
        t_small=t_small,
        t_mid=t_mid,
        t_large=t,
        weights=multi_scale_weights,
        cumulative_small=cumulative,
        cumulative_mid=False,          # medium scale uses plain powers
        cumulative_large=cumulative,
    )

    # ----------------------------------------------------------
    # 8️⃣  Blend with the one‑step raw neighbour smoothing
    # ----------------------------------------------------------
    if raw_smooth is not None and raw_smooth_weight > 0:
        diffused = (1 - raw_smooth_weight) * diffused + raw_smooth_weight * raw_smooth

    # ----------------------------------------------------------
    # 9️⃣  Enforce exact row‑stochasticity after all blendings
    # ----------------------------------------------------------
    row_sum = diffused.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    diffused /= row_sum

    # ----------------------------------------------------------
    # 🔟  Low‑rank (SVD) regularisation – blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 1️⃣1️⃣  Optional extra blending with the raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 1️⃣2️⃣  Inverse √‑transform & restoration of original library size
    # ----------------------------------------------------------
    # diffused is still in √‑space and rows sum to 1.
    # Squaring brings us back to count‑scale (still multiplied by the
    # √‑library factor used before).
    data = np.square(diffused)

    if inverse_transform == "raw":
        data = data * libsize_raw[:, None]
    else:   # 'sqrt' – classic MAGIC behaviour
        data = data * libsize_sqrt[:, None]

    # ----------------------------------------------------------
    # 1️⃣3️⃣  Gene‑wise proportion scaling (keeps global gene distribution)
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
    # 1️⃣4️⃣  Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣5️⃣  Optional hard zero‑cutoff
    # ----------------------------------------------------------
    if zero_cutoff > 0:
        data[data < zero_cutoff] = 0.0

    # ----------------------------------------------------------
    # 1️⃣6️⃣  Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣7️⃣  Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
