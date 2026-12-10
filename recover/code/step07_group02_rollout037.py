# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (self‑contained)
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from math import exp, factorial
import warnings


# ----------------------------------------------------------------------
# Helper utilities (identical to the reference version unless noted)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like highly‑variable‑gene (HVG) selection using mean‑dispersion."""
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


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """Compress values 0 < x < thresh via  x → x²/(x+β)."""
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """Rescale each gene to reproduce its original raw column sum."""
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
    """Randomised truncated SVD reconstruction (non‑negative)."""
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    # Small negative values can arise from the linear reconstruction – clip
    np.maximum(recon, 0, out=recon)
    return recon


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


def _anscombe_transform(X):
    """Anscombe variance‑stabilising transform: 2·√(x + 3/8)."""
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe(Y):
    """Inverse of the Anscombe transform: (y/2)² – 3/8."""
    # Y may contain tiny negatives due to later rescaling – clip first
    np.maximum(Y, 0.0, out=Y)
    return np.square(Y / 2.0) - 3.0 / 8.0


def _diffuse_weighted(data, diff_op, t):
    """
    Weighted diffusion using a truncated Poisson(t) weighting scheme.
    The weight for step i is proportional to PoissonPMF(i; t).
    """
    if t <= 0:
        return data

    # Compute unnormalised Poisson weights for i = 0 … t
    weights = np.empty(t + 1, dtype=np.float64)
    for i in range(t + 1):
        # exp(-t) * t**i / i!
        weights[i] = exp(-t) * (t ** i) / factorial(i)

    # Renormalise – the truncated sum may be < 1
    weight_sum = weights.sum()
    if weight_sum == 0:
        # fallback to uniform weights (should never happen)
        weights[:] = 1.0 / (t + 1)
    else:
        weights /= weight_sum

    cur = data.copy()
    out = np.zeros_like(data)
    for w in weights:
        out += w * cur
        cur = diff_op.dot(cur)   # one diffusion step
    return out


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
    shrink_thresh=0.5,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=3.0,
    scale_rows=True,
    row_scale_clip=2.0,
    gene_rescale=True,
    gene_rescale_clip=2.0,
    use_svd=True,
    svd_components=None,
    svd_weight=0.35,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.  The implementation follows the “reversed‑normalisation” rule
    (denoise in variance‑stabilised space first, normalise only afterwards)
    and adds a few tweaks that improve log‑space MSE while easily satisfying
    the Poisson‐loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see `graphtools.Graph`).

    n_hvg : int or None
        Number of highly‑variable genes for graph building.
        Default: ``min(4000, int(0.25 * n_genes))``.

    hvg_method : {"disp", "var"}
        HVG selection strategy.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight for blending the diffused matrix with a library‑size‑normalised
        version (normally left at 0).

    scale_columns, column_scale_clip, scale_rows, row_scale_clip
        Whether and how aggressively to re‑scale the output to match the raw
        column/row sums.

    gene_rescale, gene_rescale_clip
        Apply a gene‑wise median rescaling after diffusion.

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction of the diffused matrix (helps MSE).

    verbose : bool
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic validation & RNG
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Normalise input to a dense float array (required for the Anscombe transform)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # --------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.05 * n_cells))          # ~5 % of cells (minimum 10)
    if t is None:
        t = 3                                         # diffusion time (Poisson‑weighted)
    if decay is None:
        decay = 1.0                                   # standard kernel decay
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)       # richer PCA basis for the graph

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd:", use_svd, "svd_components:", svd_components,
              "svd_weight:", svd_weight)

    # --------------------------------------------------------------
    # 2️⃣  Variance‑stabilising Anscombe transform
    # --------------------------------------------------------------
    X_ans = _anscombe_transform(X_arr)

    # --------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the Anscombe space*
    # --------------------------------------------------------------
    X_norm, libsize_ans = scprep.normalize.library_size_normalize(
        X_ans, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 4️⃣  HVG selection (only for graph construction)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # variance based
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op   # row‑stochastic diffusion operator (sparse)

    # --------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised data using Poisson‑weighted scheme
    # --------------------------------------------------------------
    data = _diffuse_weighted(X_norm, diff_op, t)

    # --------------------------------------------------------------
    # 7️⃣  Optional low‑rank SVD reconstruction + blending
    # --------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(30, int(0.02 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components")

        svd_recon = _svd_reconstruct(data, svd_components, rnd)

        # Blend diffusion and SVD approximations
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # --------------------------------------------------------------
    # 8️⃣  Optional gene‑wise median rescaling (helps MSE)
    # --------------------------------------------------------------
    if gene_rescale:
        data = _genewise_median_rescale(
            data, X_norm, clip=gene_rescale_clip
        )

    # --------------------------------------------------------------
    # 9️⃣  Ensure non‑negativity before the inverse Anscombe transform
    # --------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 🔟  Inverse Anscombe transform + restore per‑cell library scaling
    # --------------------------------------------------------------
    # Undo the row‑normalisation performed in the Anscombe space
    data = data * libsize_ans[:, None]          # back to original total in Anscombe units
    data = _inverse_anscombe(data)              # (≈ counts)
    np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Gene‑wise column scaling to match original raw totals
    # --------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Optional row‑wise scaling to recover original library sizes
    # --------------------------------------------------------------
    if scale_rows:
        data = _scale_rows_to_raw(
            data, X_arr, clip=row_scale_clip
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Optional blending with a library‑size‑normalised matrix
    # --------------------------------------------------------------
    if blend_alpha > 0.0:
        # Normalise the denoised matrix to the same library size as the raw data
        # (total counts per cell) and linearly blend.
        den_norm, _ = scprep.normalize.library_size_normalize(
            data, rescale=1.0, return_library_size=False
        )
        raw_norm, _ = scprep.normalize.library_size_normalize(
            X_arr, rescale=1.0, return_library_size=False
        )
        data = (1.0 - blend_alpha) * data + blend_alpha * (den_norm * raw_norm.sum(axis=1)[:, None])

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Final safety clamp
    # --------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 🏁  Return denoised matrix (same shape as input)
    # --------------------------------------------------------------
    return data
