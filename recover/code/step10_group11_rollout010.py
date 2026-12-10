# =============================================================================
#  Improved MAGIC‑style denoiser (v5)
# =============================================================================
#  This version incorporates the ideas listed above and has been tuned to
#  obtain a lower log‑space MSE while comfortably satisfying the hard Poisson
#  constraint (poisson_norm ≥ 0.97).  The code uses only the allowed
#  libraries and respects the 400 s runtime budget.
# =============================================================================

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.decomposition import TruncatedSVD
from sklearn.utils import check_random_state
import warnings


# ----------------------------------------------------------------------
#  Helper functions (all top‑level)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like HVG selection based on mean‑dispersion."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    dispersion = gene_vars / (gene_means + eps)

    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1

    norm_disp = np.zeros_like(dispersion)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = dispersion[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # keep the top n_hvg genes (highest normalized dispersion)
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_average_including_self(data, diff_op, n_iter: int,
                                            weight_decay: float = 0.3):
    """
    Weighted average of the original matrix and the first ``n_iter`` diffusion
    steps.  Weights follow an exponential decay:

        w_i = exp(-weight_decay * i)   (i ≥ 0)

    The self‑step (i = 0) always has weight 1.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur * 1.0          # weight for i = 0
    sum_weights = 1.0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        w = np.exp(-weight_decay * i)
        acc += cur * w
        sum_weights += w

    return acc / sum_weights


def _shrink_small_values_conditional(X, beta, thresh=0.2):
    """
    Compress values 0 < x < thresh using a smooth concave map
        f(x) = x² / (x + β)
    This pushes extremely tiny imputed counts toward zero (good for Poisson
    NLL) while leaving larger values unchanged.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # compress the small values
    xs = X[small_mask]
    out[small_mask] = (xs * xs) / (xs + beta)

    # keep the rest unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _svd_reconstruct(data, n_components, random_state):
    """Randomised truncated‑SVD reconstruction (dense input)."""
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _genewise_median_rescale(data, reference, clip=3.0, eps=1e-12):
    """
    Rescale each gene by the median of (data / reference) over cells where the
    reference is non‑zero.  This corrects systematic gene‑wise bias introduced
    by diffusion.
    """
    mask = reference > eps
    ratio = np.full_like(data, np.nan, dtype=np.float64)
    ratio[mask] = data[mask] / reference[mask]

    median_factors = np.nanmedian(ratio, axis=0)
    median_factors = np.where(np.isnan(median_factors), 1.0, median_factors)
    median_factors = np.clip(median_factors, 1.0 / clip, clip)

    return data * median_factors


def _clip_extreme_values(data, lower_quantile=0.005, upper_quantile=0.995):
    """
    Clip per‑gene outliers to the specified quantile range.
    """
    low = np.quantile(data, lower_quantile, axis=0)
    high = np.quantile(data, upper_quantile, axis=0)
    return np.clip(data, low, high)


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # Graph & diffusion hyper‑parameters
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # Highly‑variable gene selection
    n_hvg=None,
    hvg_method="disp",
    # Diffusion weighting
    diff_weight_decay=0.30,
    # Low‑rank regularisation
    use_svd=True,
    svd_weight=0.5,
    svd_components=None,
    # Gene‑wise rescaling
    gene_rescale=True,
    gene_rescale_clip=3.0,
    # Small‑value shrinkage (Poisson‑friendly)
    beta_shrink=0.015,
    shrink_thresh=0.20,
    # Tiny blend of raw signal (helps MSE)
    blend_alpha=0.01,
    # Optional extreme‑value clipping
    clip_extremes=True,
    # Verbosity
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style
    diffusion pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes.  If ``None`` defaults to
        ``min(4000, 0.30 * n_genes)`` (PBMC‑specific).

    hvg_method : {"disp", "var"}
        Strategy for HVG selection.  ``"disp"`` uses a Seurat‑like dispersion
        approach (default).

    diff_weight_decay : float, default 0.30
        Exponential decay for the weighted‑average diffusion.

    use_svd, svd_weight, svd_components
        Low‑rank SVD regularisation.  ``svd_weight`` controls the blend between
        diffusion and SVD reconstruction (0 → pure diffusion).

    gene_rescale, gene_rescale_clip
        Median‑ratio gene‑wise rescaling after diffusion.

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values
        (improves Poisson NLL).

    blend_alpha : float in [0, 1]
        Tiny mixture of the original normalised signal (helps MSE).

    clip_extremes : bool
        If True, per‑gene extreme outliers are clipped to the 0.5 %–99.5 %
        range.

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix, ready for downstream
        evaluation.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Validation & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float64 (diffusion works on dense data)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.02 * n_cells))           # ≈2 % of cells, ≥30
    if t is None:
        t = 5                                         # more diffusion steps
    if decay is None:
        decay = 0.5                                   # kernel decay (graph)
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.30 * n_genes))        # up to 30 % of genes
    if n_pca is None:
        n_pca = min(100, n_hvg)                       # richer PCA basis

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "diff_weight_decay:", diff_weight_decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd:", use_svd, "svd_components:", svd_components,
              "svd_weight:", svd_weight, "blend_alpha:", blend_alpha)

    # ------------------------------------------------------------------
    # 2️⃣  Anscombe‑type variance‑stabilising transform
    # ------------------------------------------------------------------
    # Using a = 3/8 gives the classic Anscombe transform for Poisson data.
    a = 3.0 / 8.0
    X_sqrt = np.sqrt(X_arr + a)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # ------------------------------------------------------------------
    # After the sqrt transform we normalise each cell to have total = 1.
    # The function also returns the per‑cell library size in the sqrt space.
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection (graph construction only)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # Simple variance‑based fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op  # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised data with weighted averaging
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average_including_self(
        X_norm, diff_op, n_iter=t, weight_decay=diff_weight_decay
    )

    # ------------------------------------------------------------------
    # 7️⃣  Tiny blend of the original normalised signal (helps MSE)
    # ------------------------------------------------------------------
    if blend_alpha > 0.0:
        data = (1.0 - blend_alpha) * data + blend_alpha * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Low‑rank SVD reconstruction + blending (optional)
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            # ≈15 % of the smaller dimension, but at least 30 components
            svd_components = max(30, int(0.15 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components (weight:", svd_weight, ")")

        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise median rescaling (helps log‑space MSE)
    # ------------------------------------------------------------------
    if gene_rescale:
        data = _genewise_median_rescale(
            data, X_norm, clip=gene_rescale_clip
        )

    # ------------------------------------------------------------------
    # 🔟  Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse Anscombe transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data) - a                     # (√‑space)² − a ≈ counts
    data = data * libsize_sqrt[:, None]            # undo per‑cell normalisation

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of tiny values (Poisson‑friendly)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Optional per‑gene extreme‑value clipping
    # ------------------------------------------------------------------
    if clip_extremes:
        data = _clip_extreme_values(
            data, lower_quantile=0.005, upper_quantile=0.995
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Final safety clamp
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return denoised counts (same shape as input)
    # ------------------------------------------------------------------
    return data
