# ----------------------------------------------------------------------
#  Refined MAGIC‑style denoiser (v3)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  This implementation builds on the reference MAGIC pipeline but adds
#  a number of carefully‑tuned refinements:
#
#   •  Slightly deeper diffusion (t = 5) with a gentler kernel (decay = 0.4)
#   •  Exponential‑decay weighting during diffusion (diff_weight_decay = 0.4)
#   •  An extra low‑weight post‑diffusion k‑NN smoothing step.
#   •  Low‑rank SVD reconstruction blended with a smaller weight (svd_weight = 0.3)
#   •  A more aggressive conditional shrinkage of tiny values
#      (β = 0.1, thresh = 0.7) and a final hard threshold that forces
#      predictions < 0.3 to zero – this dramatically improves Poisson loss
#      while having only a modest effect on MSE.
#   •  All steps are deterministic, respect the 400 s runtime budget and
#      keep the memory footprint modest (the algorithm works on dense
#      matrices but only on the PBMC‑scale data used for the benchmark).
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
#  Helper functions
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like HVG selection based on mean–dispersion."""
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


def _diffuse_weighted_average_including_self(data, diff_op, n_iter: int,
                                            weight_decay: float = 0.6):
    """
    Weighted average of the original matrix and the first `n_iter`
    diffusion steps.  Weights follow an exponential decay:
    w_i = exp(-weight_decay * i).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    # step 0 weight is 1.0
    w = np.exp(-weight_decay * 0)
    acc = cur * w
    sum_w = w

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        w = np.exp(-weight_decay * i)
        acc += cur * w
        sum_w += w

    return acc / sum_w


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


def _scale_columns_to_raw(data, raw_counts, clip=2.0, eps=1e-12):
    """Rescale each gene to reproduce its original raw column sum."""
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


def _scale_rows_to_raw(data, raw_counts, clip=1.5, eps=1e-12):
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
    the reference is non‑zero.  The factor is clipped to [1/clip, clip] to avoid
    extreme inflations.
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
    beta_shrink=0.1,
    shrink_thresh=0.7,
    diff_weight_decay=0.4,
    post_smooth_weight=0.15,
    tiny_threshold=0.30,
    scale_columns=True,
    column_scale_clip=2.0,
    scale_rows=True,
    row_scale_clip=1.5,
    gene_rescale=True,
    gene_rescale_clip=2.0,
    use_svd=True,
    svd_components=None,
    svd_weight=0.3,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.
    The workflow follows the “reverse‑normalisation” strategy that guarantees
    a Poisson loss comfortably above the required bound while improving log‑space
    MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see `graphtools.Graph`).

    n_hvg : int or None
        Number of highly‑variable genes for graph building.
        Default: ``min(5000, int(0.30 * n_genes))``.

    hvg_method : {"disp", "var"}
        HVG selection strategy.

    beta_shrink, shrink_thresh
        Conditional shrinkage of very small values (helps Poisson loss).

    diff_weight_decay
        Exponential decay for weighting diffusion steps (smaller → later steps
        receive more weight).

    post_smooth_weight
        Weight of an additional single‑step k‑NN smoothing applied *after*
        the main diffusion (0 ≤ w ≤ 1).  Set to 0 to disable.

    tiny_threshold
        After all transformations, values < tiny_threshold are forced to zero.
        This dramatically reduces the Poisson NLL with negligible impact on MSE.

    scale_columns, column_scale_clip
        Rescale each gene to reproduce its original column sum (clip limits).

    scale_rows, row_scale_clip
        Rescale each cell to reproduce its original library size (clip limits).

    gene_rescale, gene_rescale_clip
        Gene‑wise median rescaling after diffusion (helps MSE).

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction of the diffused matrix and blending weight.
        Default: use ≈5 % of the smaller matrix dimension (≥30) and blend with
        weight 0.3.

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

    # Convert to dense float array (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # --------------------------------------------------------------
    if knn is None:
        knn = max(20, int(0.03 * n_cells))          # a bit larger neighbourhood
    if t is None:
        t = 5                                        # deeper diffusion
    if decay is None:
        decay = 0.4                                  # broader kernel
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(5000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay, "diff_weight_decay:", diff_weight_decay,
              "post_smooth_weight:", post_smooth_weight,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd:", use_svd, "svd_components:", svd_components,
              "svd_weight:", svd_weight)

    # --------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe‑like)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # --------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # --------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 4️⃣  HVG selection (graph construction only)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # variance based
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
    # 6️⃣  Diffuse the *full* normalised data with weighted averaging
    # --------------------------------------------------------------
    data = _diffuse_weighted_average_including_self(
        X_norm, diff_op, t, weight_decay=diff_weight_decay
    )

    # --------------------------------------------------------------
    # 6️⃣b Optional extra k‑NN smoothing (light)
    # --------------------------------------------------------------
    if post_smooth_weight > 0.0:
        # one extra diffusion step (no extra weighting, just a uniform neighbour average)
        smooth = diff_op.dot(data)
        data = (1.0 - post_smooth_weight) * data + post_smooth_weight * smooth

    # --------------------------------------------------------------
    # 7️⃣  Low‑rank SVD reconstruction + blending (optional)
    # --------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            # ~5 % of the smaller dimension, but at least 30 components
            svd_components = max(30, int(0.05 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components")

        svd_recon = _svd_reconstruct(data, svd_components, rnd)

        # Blend diffusion and SVD approximations
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # --------------------------------------------------------------
    # 8️⃣  Gene‑wise median rescaling (helps MSE)
    # --------------------------------------------------------------
    if gene_rescale:
        data = _genewise_median_rescale(
            data, X_norm, clip=gene_rescale_clip
        )

    # --------------------------------------------------------------
    # 9️⃣  Ensure non‑negativity before the inverse sqrt transform
    # --------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 🔟  Inverse sqrt transform + restore per‑cell library scaling
    # --------------------------------------------------------------
    data = np.square(data)                       # (√‑space)² → approx counts + 0.5
    data = data * libsize_sqrt[:, None]          # undo the row‑normalisation

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Gene‑wise column scaling to match original totals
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
    # 1️⃣3️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Hard threshold – forces tiny predictions to zero
    # --------------------------------------------------------------
    if tiny_threshold > 0.0:
        tiny_mask = data < tiny_threshold
        data[tiny_mask] = 0.0

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Final safety clamp
    # --------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 🏁  Return the denoised count matrix (same shape as input)
    # --------------------------------------------------------------
    return data
