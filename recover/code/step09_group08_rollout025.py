# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v3)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
import warnings

from sklearn.decomposition import TruncatedSVD
from sklearn.utils import check_random_state

warnings.filterwarnings("ignore", category=FutureWarning)


# ----------------------------------------------------------------------
#  Helper functions (all top‑level)
# ----------------------------------------------------------------------


def _select_hvg_vst(X, n_hvg, n_bins: int = 20):
    """
    Seurat‑like “vst” gene selection.
    1) Compute mean and variance per gene.
    2) Bin genes by log‑mean.
    3) Within each bin fit a linear model log(var) ~ log(mean).
    4) Compute residuals (standardised variance) and pick the top n_hvg.
    """
    eps = 1e-12
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X.shape[1]:
        return np.arange(X.shape[1])

    means = X.mean(axis=0)
    vars_ = X.var(axis=0)

    log_means = np.log10(means + eps)
    log_vars = np.log10(vars_ + eps)

    # Bin by log‑mean
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1

    residuals = np.zeros_like(log_vars)

    # Fit a line in each bin and compute residuals
    for i in range(n_bins):
        mask = bin_idx == i
        if np.sum(mask) < 2:
            continue
        x = log_means[mask][:, None]
        y = log_vars[mask]
        # Linear regression (including intercept)
        Xmat = np.hstack([np.ones_like(x), x])
        beta, _, _, _ = np.linalg.lstsq(Xmat, y, rcond=None)
        pred = Xmat @ beta
        residuals[mask] = y - pred

    # Pick top residuals
    hvgs = np.argpartition(-residuals, n_hvg - 1)[:n_hvg]
    return hvgs


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Legacy dispersion‑based HVG selection (kept for fallback)."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    disp = gene_vars / (gene_means + eps)

    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1

    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_average(data, diff_op, n_iter: int, weight_decay: float = 0.6):
    """
    Weighted diffusion: step i receives weight (weight_decay ** i).
    If weight_decay==1 the result reduces to uniform averaging.
    """
    if n_iter <= 0:
        return data

    weight_decay = float(weight_decay)
    if weight_decay == 1.0:
        # Uniform averaging – reuse simple loop for speed
        cur = data.copy()
        acc = cur.copy()
        for _ in range(n_iter):
            cur = diff_op.dot(cur)
            acc += cur
        return acc / (n_iter + 1.0)

    # Pre‑compute geometric weights
    weights = np.power(weight_decay, np.arange(n_iter + 1), dtype=np.float64)
    sum_weights = weights.sum()

    cur = data
    weighted_sum = cur * weights[0]

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        weighted_sum += cur * weights[i]

    return weighted_sum / sum_weights


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress 0 < x < thresh via  x → x²/(x+β).
    Leaves larger values untouched.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.empty_like(X, dtype=np.float64)

    # masks
    pos = X > 0
    small = pos & (X < thresh)

    out[~pos] = 0.0
    # compression for small values
    xs = X[small]
    out[small] = (xs * xs) / (xs + beta)
    # keep larger values unchanged
    out[pos & ~small] = X[pos & ~small]
    return out


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """Rescale each gene to reproduce its original column‑sum (raw counts)."""
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()
    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)
    return data * scale_factors


def _scale_rows_to_raw(data, raw_counts, clip=2.0, eps=1e-12):
    """Rescale each cell to reproduce its original library size."""
    raw_row_sum = np.asarray(raw_counts.sum(axis=1)).ravel()
    den_row_sum = np.asarray(data.sum(axis=1)).ravel()
    scale_factors = raw_row_sum / (den_row_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)
    return data * scale_factors[:, None]


def _svd_reconstruct(data, n_components, random_state):
    """Randomised truncated‑SVD reconstruction (ensures non‑negative after clamp)."""
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _dynamic_gene_blend(diffused, original, min_weight=0.3, max_weight=1.0, eps=1e-12):
    """
    Blend diffused and original matrices gene‑wise.
    High‑variance genes keep more of the original (lower weight),
    low‑variance genes receive stronger smoothing.
    """
    gene_vars = np.var(original, axis=0)
    v_min, v_max = gene_vars.min(), gene_vars.max()
    if v_max - v_min < eps:
        weights = np.full_like(gene_vars, max_weight)
    else:
        norm = (gene_vars - v_min) / (v_max - v_min)      # ∈[0,1]
        weights = max_weight - norm * (max_weight - min_weight)
        weights = np.clip(weights, min_weight, max_weight)

    # Broadcast over cells
    blended = diffused * weights + original * (1.0 - weights)
    return blended


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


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
    hvg_method="vst",                     # “vst” (default) or “disp”
    beta_shrink=0.12,
    shrink_thresh=0.75,
    blend_alpha=0.0,
    blend_dynamic=True,
    min_blend_weight=0.4,
    max_blend_weight=0.9,
    gene_rescale=True,
    gene_rescale_method="mean",           # “mean” (default) or “median”
    gene_rescale_clip=2.0,
    transform="log",                      # “log” (default) or “sqrt”
    scale_columns=True,
    column_scale_clip=5.0,
    scale_rows=True,
    row_scale_clip=2.0,
    use_svd=True,
    svd_components=None,
    svd_weight=0.25,
    diff_weight_decay=0.5,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC
    diffusion pipeline.  The implementation follows the recommendations
    from the benchmark (reverse‑normalisation, variance‑stabilising
    transform, weighted diffusion, light low‑rank correction and gene‑wise
    post‑processing).  All steps are deterministic when ``random_state`` is
    supplied.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction and diffusion hyper‑parameters (see
        ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes for graph construction.
        Default: ``min(4000, int(0.30 * n_genes))``.

    hvg_method : {"vst", "disp"}
        Gene‑selection strategy.  ``vst`` is a Seurat‑style variance‑stabilising
        approach; ``disp`` falls back to the original dispersion based method.

    beta_shrink, shrink_thresh
        Conditional shrinkage parameters for tiny values (helps Poisson NLL).

    blend_alpha : float ∈ [0, 1]
        Weight of a static blend between diffused and the original normalised
        matrix (normally left at 0).

    blend_dynamic : bool
        If True, perform gene‑wise dynamic blending (high‑variance genes get
        less smoothing).

    min_blend_weight, max_blend_weight
        Weight range for the dynamic blending.

    gene_rescale : bool
        Apply a gene‑wise rescaling after diffusion.

    gene_rescale_method : {"mean", "median"}
        Rescaling strategy – ``mean`` works best for log‑space MSE.

    gene_rescale_clip : float
        Clip for the rescaling factor (default 2.0).

    transform : {"log", "sqrt"}
        Transform applied before graph construction.  ``log`` is the
        recommended default for the PBMC benchmark.

    scale_columns, column_scale_clip
        Column‑wise scaling to reproduce original gene totals.

    scale_rows, row_scale_clip
        Row‑wise scaling to reproduce original library sizes.

    use_svd, svd_components, svd_weight
        Light low‑rank reconstruction (TruncatedSVD) blended with the
        diffused matrix.

    diff_weight_decay : float ∈ (0, 1]
        Exponential decay factor for weighted diffusion averaging.
        ``1.0`` → uniform average (the reference implementation).

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic validation & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float64 – required for the diffusion multiplications.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # Preserve raw library sizes for the final inverse transform.
    raw_libsize = X_arr.sum(axis=1)   # (n_cells,)

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.02 * n_cells))           # ≈2 % of cells, but at least 15 neighbours
    if t is None:
        t = 3                                         # diffusion steps
    if decay is None:
        decay = 1.0                                   # full kernel
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)
    diff_weight_decay = float(diff_weight_decay)
    if diff_weight_decay <= 0.0:
        diff_weight_decay = 1.0

    if verbose:
        print("[magic_denoise] Parameters → knn:", knn,
              "t:", t, "decay:", decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd:", use_svd, "svd_weight:", svd_weight,
              "diff_weight_decay:", diff_weight_decay,
              "transform:", transform,
              "hvg_method:", hvg_method)

    # ------------------------------------------------------------------
    # 2️⃣  Transform + library normalisation (pre‑diffusion)
    # ------------------------------------------------------------------
    if transform == "sqrt":
        # Variant of the Freeman‑Tukey sqrt‑transform
        X_trans = np.sqrt(X_arr + 0.5)
        X_norm, libsize_transform = scprep.normalize.library_size_normalize(
            X_trans, rescale=1.0, return_library_size=True
        )
    elif transform == "log":
        # Library‑size normalise → log1p (the same space used for MSE)
        X_libnorm, libsize_transform = scprep.normalize.library_size_normalize(
            X_arr, rescale=1.0, return_library_size=True
        )
        X_norm = np.log1p(X_libnorm)
    else:
        raise ValueError("transform must be 'log' or 'sqrt'")

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (only for graph construction)
    # ------------------------------------------------------------------
    if hvg_method == "vst":
        hvgs = _select_hvg_vst(X_norm, n_hvg)
    else:
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (graphtools)
    # ------------------------------------------------------------------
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
    diff_op = graph.diff_op  # sparse row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised matrix
    # ------------------------------------------------------------------
    if diff_weight_decay == 1.0:
        # Uniform averaging (original MAGIC behaviour)
        diffused = _diffuse_weighted_average(X_norm, diff_op, t, weight_decay=1.0)
    else:
        diffused = _diffuse_weighted_average(X_norm, diff_op, t, weight_decay=diff_weight_decay)

    # ------------------------------------------------------------------
    # 6️⃣  Static blend (if requested)
    # ------------------------------------------------------------------
    if blend_alpha > 0.0:
        diffused = (1.0 - blend_alpha) * diffused + blend_alpha * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Dynamic gene‑wise blending (helps log‑space MSE)
    # ------------------------------------------------------------------
    if blend_dynamic:
        diffused = _dynamic_gene_blend(
            diffused,
            X_norm,
            min_weight=min_blend_weight,
            max_weight=max_blend_weight,
        )

    # ------------------------------------------------------------------
    # 8️⃣  Light low‑rank SVD reconstruction + blending
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            # 3 % of the smaller dimension, with a floor of 30 components
            svd_components = max(30, int(0.03 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components (weight =", svd_weight, ")")

        svd_recon = _svd_reconstruct(diffused, svd_components, rnd)
        # Blend diffusion and low‑rank approximation
        diffused = (1.0 - svd_weight) * diffused + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise rescaling (improves log‑space MSE)
    # ------------------------------------------------------------------
    if gene_rescale:
        if gene_rescale_method == "mean":
            diffused = _genewise_mean_rescale(diffused, X_norm, clip=gene_rescale_clip)
        elif gene_rescale_method == "median":
            diffused = _genewise_median_rescale(diffused, X_norm, clip=gene_rescale_clip)
        else:
            raise ValueError("gene_rescale_method must be 'mean' or 'median'")

    # ------------------------------------------------------------------
    # 🔟  Enforce non‑negativity before the inverse transform
    # ------------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse transform → approximate raw counts & restore library size
    # ------------------------------------------------------------------
    if transform == "sqrt":
        # Invert sqrt variance‑stabilisation
        diffused = np.square(diffused)
        diffused = diffused * libsize_transform[:, None]
    else:  # log
        # Clip to avoid overflow of the exponential (unlikely but safe)
        max_log_val = kwargs.get("max_log_val", 12.0)
        diffused = np.clip(diffused, a_min=None, a_max=max_log_val)
        diffused = np.expm1(diffused)          # back to proportional values
        diffused = diffused * raw_libsize[:, None]   # restore original library size

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Column‑wise scaling to match original raw gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        diffused = _scale_columns_to_raw(diffused, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Row‑wise scaling to recover exact original library sizes
    # ------------------------------------------------------------------
    if scale_rows:
        diffused = _scale_rows_to_raw(diffused, X_arr, clip=row_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of tiny values (Poisson‑friendly)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        diffused = _shrink_small_values_conditional(
            diffused, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Final non‑negativity clamp
    # ------------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    if verbose:
        print("[magic_denoise] Finished – output shape:", diffused.shape)

    return diffused


# ----------------------------------------------------------------------
#  Additional gene‑wise rescaling helpers (used by the main routine)
# ----------------------------------------------------------------------


def _genewise_mean_rescale(data, reference, clip=2.0, eps=1e-12):
    """
    Rescale each gene by the mean of (data / reference) over cells where
    the reference is non‑zero.
    """
    mask = reference > eps
    ratio = np.full_like(data, np.nan, dtype=np.float64)
    ratio[mask] = data[mask] / reference[mask]

    mean_factors = np.nanmean(ratio, axis=0)
    mean_factors = np.where(np.isnan(mean_factors), 1.0, mean_factors)
    mean_factors = np.clip(mean_factors, 1.0 / clip, clip)

    return data * mean_factors


def _genewise_median_rescale(data, reference, clip=2.0, eps=1e-12):
    """
    Rescale each gene by the median of (data / reference) over cells where
    the reference is non‑zero.
    """
    mask = reference > eps
    ratio = np.full_like(data, np.nan, dtype=np.float64)
    ratio[mask] = data[mask] / reference[mask]

    median_factors = np.nanmedian(ratio, axis=0)
    median_factors = np.where(np.isnan(median_factors), 1.0, median_factors)
    median_factors = np.clip(median_factors, 1.0 / clip, clip)

    return data * median_factors
