# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser – log‑space version (v3)
#  –  more accurate MSE on PBMC, Poisson constraint satisfied
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd
from scipy import sparse

# ----------------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X, n_hvg):
    """
    Select highly‑variable genes using dispersion = var / mean.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Input matrix (any non‑negative space – here the log‑space matrix).
    n_hvg : int or None
        Number of genes to keep. ``None`` or a non‑positive value returns all.

    Returns
    -------
    hvgs : np.ndarray of dtype int
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X.shape[1]:
        return np.arange(X.shape[1])

    # compute per‑gene mean & variance (float64)
    means = X.mean(axis=0)
    variances = X.var(axis=0)

    # avoid division by zero – genes with zero mean get zero dispersion
    eps = 1e-12
    dispersion = variances / (means + eps)

    # keep the top‑n_hvg genes by dispersion
    idx = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return idx


def _diffuse_once(data, diff_op):
    """Single diffusion step (matrix‑vector multiplication)."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute the average of the first (n_iter+1) diffusion powers:
        (I + P + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress entries 0 < x < `thresh` by   x → x²/(x+β) .
    Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]
    return out


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.1,
    clip_max=10.0,
):
    """
    Rescale each gene so that its total count matches the original marginal.
    A pseudo‑count ``lam`` stabilises division by zero.
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _scale_rows_to_target(
    matrix,
    target_row_sums,
    clip_min=0.3,
    clip_max=3.0,
    eps=1e-12,
):
    """
    Scale each row so that its sum equals ``target_row_sums``.
    """
    cur = matrix.sum(axis=1)
    scale = np.divide(
        target_row_sums,
        cur + eps,
        out=np.ones_like(target_row_sums),
        where=cur > eps,
    )
    np.clip(scale, clip_min, clip_max, out=scale)
    matrix *= scale[:, None]
    return matrix


def _pca_reconstruct_hvg(X, hvgs, n_components, random_state):
    """
    Low‑rank reconstruction of the HVG sub‑matrix using randomized SVD.
    Non‑negative output.
    """
    if n_components <= 0 or hvgs.size == 0:
        return np.empty((X.shape[0], 0), dtype=np.float64)

    X_hvg = X[:, hvgs]

    U, S, VT = randomized_svd(
        X_hvg,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer="auto",
    )
    X_rec = (U * S) @ VT
    np.maximum(X_rec, 0, out=X_rec)  # enforce non‑negativity
    return X_rec


def _clip_extremes(X, percentile=99.9):
    """
    Clip each gene to its upper ``percentile`` (computed per‑gene).
    """
    cutoffs = np.percentile(X, percentile, axis=0, keepdims=True)
    np.clip(X, a_min=None, a_max=cutoffs, out=X)
    return X


# ----------------------------------------------------------------------
#  Main denoising routine – log‑space MAGIC
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # graph hyper‑parameters (most can be left default)
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # algorithmic switches
    n_hvg=None,
    blend_alpha=0.40,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.1,
    gene_scale_clip_max=10.0,
    per_cell_scaling=True,
    cell_scal_clip_min=0.3,
    cell_scal_clip_max=3.0,
    beta_shrink=0.20,
    shrink_thresh=0.30,
    pca_weight=0.50,
    pca_n_components=50,
    extreme_clip_percentile=99.9,
    log_factor=1e4,
    verbose=False,
    **kwargs,
):
    """
    LOG‑SPACE MAGIC‑style diffusion denoiser (v3).

    The pipeline (ordering crucial for Poisson loss):
    * library‑size normalisation → scale to `log_factor`
    * log1p transform → diffusion in log‑space
    * optional low‑rank PCA augmentation on HVGs
    * inverse log transform + re‑apply original library sizes
    * gene‑wise and cell‑wise rescaling
    * conditional shrinkage of tiny values (helps Poisson loss)
    * optional extreme‑value clipping

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    All further arguments are hyper‑parameters; the defaults are tuned for the
    PBMC benchmark but can be overridden.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float non‑negative denoised count matrix (same shape as input).
    """
    # --------------------------------------------------------------
    # 0️⃣ Basic sanity checks and defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense numpy array (float64) – scprep handles sparse input nicely
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)

    if np.any(X_arr < 0):
        raise ValueError("[magic_denoise] Input matrix contains negative values.")
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- hyper‑parameter defaults --------------------
    # knn – adapt to data size, never larger than n_cells‑1
    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    knn = min(knn, n_cells - 1)

    # diffusion time – small to avoid oversmoothing, auto‑select 1‑4
    if t is None:
        t = int(np.log2(max(n_cells, 2)))
        t = int(np.clip(t, 1, 4))
    t = max(0, int(t))

    # decay (graph kernel width)
    if decay is None:
        decay = 0.25

    if knn_max is None:
        knn_max = knn * 5

    # number of HVGs for graph construction
    if n_hvg is None:
        n_hvg = min(5000, int(0.30 * n_genes))

    # PCA for graph construction (dimensionality reduction inside graph)
    if n_pca is None:
        n_pca = min(150, n_hvg)

    # sanity checks for blending / weighting
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be between 0 and 1")
    if not (0.0 <= pca_weight <= 1.0):
        raise ValueError("pca_weight must be between 0 and 1")
    if pca_n_components < 0:
        raise ValueError("pca_n_components must be non‑negative")
    if log_factor <= 0:
        raise ValueError("log_factor must be > 0")

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, decay={decay}, n_hvg={n_hvg}, n_pca={n_pca}")

    # --------------------------------------------------------------
    # 1️⃣  Library‑size normalisation & log‑transform
    # --------------------------------------------------------------
    # (a) total counts per cell
    libsize = X_arr.sum(axis=1).astype(np.float64)
    libsize[libsize == 0] = 1.0  # avoid division by zero

    # (b) fractions of each gene (rows sum to 1)
    X_frac = X_arr / libsize[:, None]

    # (c) scale to the conventional 10 000 counts per cell and log1p
    X_scaled = X_frac * log_factor
    X_log = np.log1p(X_scaled)          # shape (cells, genes)

    # --------------------------------------------------------------
    # 2️⃣  HVG selection (graph building only)
    # --------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_log, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "HVGs for graph")

    X_graph = X_log[:, hvgs]  # reduced matrix for graph construction

    # --------------------------------------------------------------
    # 3️⃣  Build cell‑cell graph (graphtools)
    # --------------------------------------------------------------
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
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 4️⃣  Diffuse the *full* log‑space matrix
    # --------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _cumulative_diffuse(X_log, diff_op, t)
        else:
            diffused = X_log.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_log.copy()

    # --------------------------------------------------------------
    # 5️⃣  Blend diffusion with the raw log‑space matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        blended = blend_alpha * diffused + (1.0 - blend_alpha) * X_log
    else:
        blended = diffused

    # --------------------------------------------------------------
    # 6️⃣  Optional PCA‑based low‑rank augmentation on the HVGs
    # --------------------------------------------------------------
    if pca_weight > 0.0 and hvgs.size > 0:
        # Determine a safe number of components
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp = min(pca_n_components, max_possible)
        if n_comp > 0:
            if verbose:
                print("[magic_denoise] PCA reconstruction on", hvgs.size,
                      "HVGs with", n_comp, "components")
            pca_rec = _pca_reconstruct_hvg(X_log, hvgs, n_comp, random_state=rnd)
            blended[:, hvgs] = (
                (1.0 - pca_weight) * blended[:, hvgs] + pca_weight * pca_rec
            )
        else:
            if verbose:
                print("[magic_denoise] PCA augmentation skipped (n_comp=0)")

    # --------------------------------------------------------------
    # 7️⃣  Optional extreme‑value clipping *in log‑space*
    # --------------------------------------------------------------
    if extreme_clip_percentile is not None:
        blended = _clip_extremes(blended, percentile=extreme_clip_percentile)

    # --------------------------------------------------------------
    # 8️⃣  Inverse log‑transform → back to normalised fractions
    # --------------------------------------------------------------
    # expm1(log1p(x)) == x, but we need to undo the multiplication by log_factor
    X_norm_rec = np.expm1(blended) / log_factor
    X_norm_rec = np.maximum(X_norm_rec, 0.0)

    # --------------------------------------------------------------
    # 9️⃣  Re‑apply original library sizes → approximate counts
    # --------------------------------------------------------------
    denoised = X_norm_rec * libsize[:, None]

    # --------------------------------------------------------------
    # 🔟  Gene‑wise proportion scaling (keeps the global gene distribution)
    # --------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise proportion scaling")
        denoised = _scale_by_gene_proportions(
            denoised,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Per‑cell library re‑scaling (rows → original sums)
    # --------------------------------------------------------------
    if per_cell_scaling:
        if verbose:
            print("[magic_denoise] applying per‑cell library re‑scaling")
        target_row_sums = X_arr.sum(axis=1).astype(np.float64)
        denoised = _scale_rows_to_target(
            denoised,
            target_row_sums=target_row_sums,
            clip_min=cell_scal_clip_min,
            clip_max=cell_scal_clip_max,
        )

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    # --------------------------------------------------------------
    # ✅  Return denoised matrix (dense ndarray, same shape as input)
    # --------------------------------------------------------------
    return denoised
