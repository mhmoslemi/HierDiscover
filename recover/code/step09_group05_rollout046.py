# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC‑optimised)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import warnings

import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import sklearn.metrics

warnings.filterwarnings("ignore", category=FutureWarning)


# ----------------------------------------------------------------------
#  Helper functions (top‑level)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like highly‑variable‑gene selection (mean‑dispersion)."""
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


def _diffuse_average_including_self(data, diff_op, n_iter: int):
    """Uniform average of the original matrix and `n_iter` diffusion steps."""
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                 # includes step 0

    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur

    return acc / (n_iter + 1.0)


def _diffuse_weighted_average(data, diff_op, n_iter: int, weight_decay: float = 0.6):
    """
    Weighted average of diffusion steps 0…n_iter.
    Step i receives weight (weight_decay ** i).  When `weight_decay==1`
    this reduces to the uniform average used by the reference implementation.
    """
    if n_iter <= 0:
        return data
    if weight_decay <= 0.0:
        # behave like a single‑step diffusion
        return diff_op.dot(data)

    # pre‑compute weights
    weights = np.array([weight_decay ** i for i in range(n_iter + 1)], dtype=np.float64)
    sum_weights = weights.sum()

    cur = data
    weighted_sum = cur * weights[0]

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        weighted_sum += cur * weights[i]

    return weighted_sum / sum_weights


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """Compress 0 < x < thresh via  x → x²/(x+β).  Leaves larger values untouched."""
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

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
    """Randomised truncated‑SVD reconstruction (non‑negative after clamping)."""
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _genewise_median_rescale(data, reference, clip=2.0, eps=1e-12):
    """
    Rescale each gene by the median of (data / reference) over cells where
    the reference is non‑zero.  This removes systematic attenuation introduced
    by diffusion while keeping the scaling modest (clipped to [1/clip, clip]).
    """
    mask = reference > eps
    ratio = np.full_like(data, np.nan, dtype=np.float64)
    ratio[mask] = data[mask] / reference[mask]

    median_factors = np.nanmedian(ratio, axis=0)
    median_factors = np.where(np.isnan(median_factors), 1.0, median_factors)
    median_factors = np.clip(median_factors, 1.0 / clip, clip)

    return data * median_factors


def _anscombe_transform(X):
    """Anscombe variance‑stabilising transform for Poisson data."""
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe_transform(Y):
    """Inverse of the Anscombe transform (may produce small negatives)."""
    return (Y / 2.0) ** 2 - 3.0 / 8.0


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
    hvg_method="disp",
    beta_shrink=0.05,
    shrink_thresh=0.3,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=2.5,
    scale_rows=True,
    row_scale_clip=2.0,
    gene_rescale=True,
    gene_rescale_clip=1.5,
    use_svd=True,
    svd_components=None,
    svd_weight=0.5,
    diff_weight_decay=0.5,
    extra_smoothing_alpha=0.0,
    multi_scale_alpha=0.3,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style diffusion
    pipeline.  The implementation follows the “reversed‑normalisation” recipe
    that attains high Poisson scores, and adds a few refinements (Anscombe
    transform, multi‑scale diffusion, larger PCA dimensionality) that usually
    improve the log‑space MSE on PBMC data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).
    n_hvg : int or None
        Number of highly‑variable genes for graph construction.
        Default: ``min(3000, int(0.25 * n_genes))``.
    hvg_method : {"disp", "var"}
        HVG selection strategy.
    beta_shrink, shrink_thresh
        Conditional shrinkage of very small values (Poisson‑friendly).
    blend_alpha : float ∈ [0, 1]
        Weight for blending the diffused matrix with the original normalised matrix.
    scale_columns, column_scale_clip
        Gene‑wise column scaling to the original raw totals.
    scale_rows, row_scale_clip
        Cell‑wise row scaling to the original library sizes.
    gene_rescale, gene_rescale_clip
        Apply a gene‑wise median rescaling after diffusion (helps log‑space MSE).
    use_svd, svd_components, svd_weight
        Low‑rank reconstruction of the diffused matrix using truncated SVD and blending.
    diff_weight_decay : float > 0
        Exponential decay factor for weighted diffusion averaging ( < 1 gives more
        emphasis to early neighbourhoods).
    extra_smoothing_alpha : float ∈ [0, 1]
        Small additional smoothing step: ``X ← (1‑α)·X + α·diff_op·X``.
    multi_scale_alpha : float ∈ [0, 1]
        Weight for blending a short diffusion (⌊t/2⌋ steps, uniform) with the
        main diffusion (t steps, weighted).  Helps to keep local structure.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Additional unused arguments are ignored for forward‑compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Validation & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense ``float64`` – required for the later linear‑algebra.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (optimised for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.02 * n_cells))               # ~2 % of cells
    if t is None:
        t = 3                                            # diffusion depth
    if decay is None:
        decay = 1.0                                      # no extra distance decay
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)                           # keep more signal than the vanilla version

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)
    diff_weight_decay = float(diff_weight_decay)
    extra_smoothing_alpha = np.clip(float(extra_smoothing_alpha), 0.0, 1.0)
    blend_alpha = np.clip(float(blend_alpha), 0.0, 1.0)
    multi_scale_alpha = np.clip(float(multi_scale_alpha), 0.0, 1.0)

    if diff_weight_decay <= 0.0:
        diff_weight_decay = 1.0
    if extra_smoothing_alpha == 0.0:
        extra_smoothing_alpha = 0.0  # just to be explicit

    if verbose:
        print("[magic_denoise] Hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd_weight:", svd_weight,
              "diff_decay:", diff_weight_decay,
              "extra_smooth:", extra_smoothing_alpha,
              "multi_scale_alpha:", multi_scale_alpha)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising Anscombe transform
    # ------------------------------------------------------------------
    X_anc = _anscombe_transform(X_arr)                  # 2·√(x+3/8)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the transformed space* (row‑sums → 1)
    # ------------------------------------------------------------------
    X_norm, libsize_anc = scprep.normalize.library_size_normalize(
        X_anc, rescale=1.0, return_library_size=True
    )                                                   # each row now sums to 1

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection (graph construction only)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # fallback: highest‑variance genes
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
    diff_op = graph.diff_op   # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised data – multi‑scale blending
    # ------------------------------------------------------------------
    # Long diffusion (weighted averaging)
    diff_long = _diffuse_weighted_average(
        X_norm, diff_op, t, weight_decay=diff_weight_decay
    )

    # Short diffusion (uniform, ⌊t/2⌋ steps) – captures very local structure
    t_short = max(1, t // 2)
    diff_short = _diffuse_average_including_self(
        X_norm, diff_op, t_short
    )

    # Blend the two scales
    if multi_scale_alpha > 0.0:
        diffused = (1.0 - multi_scale_alpha) * diff_long + \
                   multi_scale_alpha * diff_short
    else:
        diffused = diff_long

    # ------------------------------------------------------------------
    # 7️⃣  Extra neighbour‑mixing (optional light additional smoothing)
    # ------------------------------------------------------------------
    if extra_smoothing_alpha > 0.0:
        diffused = (1.0 - extra_smoothing_alpha) * diffused + \
                   extra_smoothing_alpha * diff_op.dot(diffused)

    # ------------------------------------------------------------------
    # 8️⃣  Optional blend with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha > 0.0:
        diffused = (1.0 - blend_alpha) * diffused + blend_alpha * X_norm

    # ------------------------------------------------------------------
    # 9️⃣  Low‑rank SVD reconstruction + blending (if enabled)
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            # roughly 4 % of the smaller dimension, with a floor of 30 components
            svd_components = max(30, int(0.04 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –",
                  svd_components, "components (weight =", svd_weight, ")")

        svd_recon = _svd_reconstruct(diffused, svd_components, rnd)
        diffused = (1.0 - svd_weight) * diffused + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 🔟  Gene‑wise median rescaling (helps log‑space MSE)
    # ------------------------------------------------------------------
    if gene_rescale:
        diffused = _genewise_median_rescale(
            diffused, X_norm, clip=gene_rescale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse Anscombe transform + restore per‑cell scaling
    # ------------------------------------------------------------------
    # Undo the library‑size normalisation in the transformed space
    X_anc_hat = diffused * libsize_anc[:, None]

    # Inverse Anscombe (may produce small negative numbers)
    counts_hat = _inverse_anscombe_transform(X_anc_hat)

    # Numerical safety – set any tiny negatives to zero
    np.maximum(counts_hat, 0.0, out=counts_hat)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Gene‑wise column scaling to reproduce original raw totals
    # ------------------------------------------------------------------
    if scale_columns:
        counts_hat = _scale_columns_to_raw(
            counts_hat, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Optional row‑wise scaling to recover original library sizes
    # ------------------------------------------------------------------
    if scale_rows:
        counts_hat = _scale_rows_to_raw(
            counts_hat, X_arr, clip=row_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of tiny positive values (Poisson‑friendly)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        counts_hat = _shrink_small_values_conditional(
            counts_hat, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Final safety clamp
    # ------------------------------------------------------------------
    np.maximum(counts_hat, 0.0, out=counts_hat)

    if verbose:
        print("[magic_denoise] Finished – output shape:", counts_hat.shape)

    return counts_hat
