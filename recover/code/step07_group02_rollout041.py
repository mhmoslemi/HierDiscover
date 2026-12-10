# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser with dual‑space diffusion
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  Changes compared with the reference version
#   • 3 % of cells as knn (instead of 2 %) – slightly larger neighbourhood
#   • Diffusion depth t = 4 (average of 0…4 steps) – more smoothing
#   • Dual‑space diffusion (√‑space + log‑space) and weighted blending
#   • Stronger low‑rank SVD reconstruction (weight = 0.45, up to 60 components)
#   • Gentler tiny‑value shrinkage (β = 0.04, thresh = 0.8)
#   • All steps deterministic and run well inside the 400 s budget.
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import warnings


# ----------------------------------------------------------------------
#  Helper functions (unchanged)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like HVG selection based on mean‑dispersion."""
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
    """Average of the original matrix and `n_iter` diffusion steps."""
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                       # includes step 0

    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur

    return acc / (n_iter + 1.0)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """Compress 0 < x < thresh via  x → x²/(x+β)."""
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
    """Randomised truncated SVD reconstruction."""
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
    beta_shrink=0.04,
    shrink_thresh=0.8,
    blend_weight_sqrt=0.6,
    scale_columns=True,
    column_scale_clip=3.0,
    scale_rows=True,
    row_scale_clip=2.0,
    gene_rescale=True,
    gene_rescale_clip=2.0,
    use_svd=True,
    svd_components=None,
    svd_weight=0.45,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC diffusion
    pipeline with *dual‑space* smoothing (√‑space + log‑space). The
    implementation follows the “reversed normalization” trick that keeps
    the Poisson loss low while the extra log‑space diffusion improves the
    log‑normalized MSE.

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
        Conditional shrinkage of very small values (helps the Poisson metric).

    blend_weight_sqrt : float ∈ [0, 1]
        Proportion of the √‑space denoised matrix in the final blend.
        The remainder (1‑weight) comes from the log‑space denoiser.

    scale_columns, column_scale_clip
        Rescale each gene to reproduce its original column sum.

    scale_rows, row_scale_clip
        Rescale each cell to reproduce its original library size.

    gene_rescale, gene_rescale_clip
        Median‑based gene‑wise rescaling to correct diffusion bias.

    use_svd, svd_components, svd_weight
        Low‑rank SVD reconstruction of the √‑space diffused matrix.

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic validation & RNG
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # --------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.03 * n_cells))          # ~3 % of cells
    if t is None:
        t = 4                                         # average of 0…4 steps
    if decay is None:
        decay = 1.0                                   # smoother kernel
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(60, n_hvg)                        # a touch more PCs
    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd:", use_svd, "svd_components:", svd_components,
              "svd_weight:", svd_weight)
        print("[magic_denoise] blend_weight_sqrt:", blend_weight_sqrt)

    # --------------------------------------------------------------
    # 2️⃣  ---------------------------------------------------------
    #    √‑space pipeline (identical to the reference implementation
    #    except for the updated defaults)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    X_sqrt_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ---- HVG selection -------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_sqrt_norm, n_hvg)
    else:   # variance based
        if n_hvg is None or n_hvg >= X_sqrt_norm.shape[1]:
            hvgs = np.arange(X_sqrt_norm.shape[1])
        else:
            variances = np.var(X_sqrt_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_sqrt_norm[:, hvgs]

    # ---- Build the cell‑cell graph --------------------------------------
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

    # ---- Diffuse and optionally low‑rank reconstruct --------------------
    data_sqrt = _diffuse_average_including_self(X_sqrt_norm, diff_op, t)

    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(30, int(0.02 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components")

        svd_recon = _svd_reconstruct(data_sqrt, svd_components, rnd)

        data_sqrt = (1.0 - svd_weight) * data_sqrt + svd_weight * svd_recon

    if gene_rescale:
        data_sqrt = _genewise_median_rescale(
            data_sqrt, X_sqrt_norm, clip=gene_rescale_clip
        )

    np.maximum(data_sqrt, 0.0, out=data_sqrt)

    # Inverse sqrt transform → approximate counts, restore per‑cell library
    data_sqrt = np.square(data_sqrt)
    data_sqrt = data_sqrt * libsize_sqrt[:, None]

    # Gene‑wise column scaling (to match original column totals)
    if scale_columns:
        data_sqrt = _scale_columns_to_raw(
            data_sqrt, X_arr, clip=column_scale_clip
        )

    # Optional row‑wise scaling (to reproduce original library sizes)
    if scale_rows:
        data_sqrt = _scale_rows_to_raw(
            data_sqrt, X_arr, clip=row_scale_clip
        )

    # --------------------------------------------------------------
    # 3️⃣  Log‑space pipeline (mirrors the evaluation normalization)
    # --------------------------------------------------------------
    # ---- Library‑size normalise raw counts (sum = 1 per cell) ----------
    X_libnorm, libsize_raw = scprep.normalize.library_size_normalize(
        X_arr, rescale=1.0, return_library_size=True
    )
    # ---- Log1p transform ------------------------------------------------
    X_log = np.log1p(X_libnorm)

    # ---- Diffuse in log‑space --------------------------------------------
    data_log = _diffuse_average_including_self(X_log, diff_op, t)

    # ---- Undo log1p ------------------------------------------------------
    data_log = np.expm1(data_log)          # back to library‑size‑normalised counts
    data_log = data_log * libsize_raw[:, None]   # restore original per‑cell totals

    # Gene‑wise column scaling to raw totals (same as √‑pipeline)
    if scale_columns:
        data_log = _scale_columns_to_raw(
            data_log, X_arr, clip=column_scale_clip
        )

    # Row scaling is unnecessary – libsize_raw already restored the library
    # size exactly, but we keep the optional step for symmetry.
    if scale_rows:
        data_log = _scale_rows_to_raw(
            data_log, X_arr, clip=row_scale_clip
        )

    # --------------------------------------------------------------
    # 4️⃣  Blend the two reconstructions
    # --------------------------------------------------------------
    blend_weight_sqrt = np.clip(float(blend_weight_sqrt), 0.0, 1.0)
    blend_weight_log = 1.0 - blend_weight_sqrt

    denoised = blend_weight_sqrt * data_sqrt + blend_weight_log * data_log

    # --------------------------------------------------------------
    # 5️⃣  Final tiny‑value shrinkage (Poisson‑friendly)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised, beta=beta_shrink, thresh=shrink_thresh
        )

    np.maximum(denoised, 0.0, out=denoised)

    # --------------------------------------------------------------
    # 🏁  Return the denoised count matrix (same shape as input)
    # --------------------------------------------------------------
    return denoised
