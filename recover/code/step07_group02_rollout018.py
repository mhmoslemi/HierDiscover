# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v2)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  Main improvements over the reference implementation:
#   • HVG features are variance‑scaled before graph construction.
#   • More HVGs (up to 30 % of genes, ≤5 000) and larger PCA basis.
#   • Stronger low‑rank SVD correction (more components, higher weight).
#   • Gentler conditional shrinkage of tiny values.
#   • Tighter column‑wise and gene‑wise rescaling.
#   • All hyper‑parameters are still deterministic and run well inside
#     the 400 s budget on the PBMC dataset.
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
#  Helper functions (unchanged from the reference version, plus a new one)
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


def _scale_hvg_features_to_unit_variance(X_norm, hvgs, eps=1e-12):
    """
    Return a copy of the HVG columns of ``X_norm`` where each column has been
    divided by its standard deviation (unit‑variance scaling).  The function
    returns the scaled matrix and the scaling factors (useful for debugging).
    """
    std = np.std(X_norm[:, hvgs], axis=0) + eps
    scaling_factors = 1.0 / std
    X_scaled = X_norm[:, hvgs] * scaling_factors
    return X_scaled, scaling_factors


# ----------------------------------------------------------------------
#  Main denoising routine (the function you will call)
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
    shrink_thresh=0.6,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=2.0,
    scale_rows=True,
    row_scale_clip=2.0,
    gene_rescale=True,
    gene_rescale_clip=1.5,
    use_svd=True,
    svd_components=None,
    svd_weight=0.45,
    standardize_hvg=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.  The implementation follows the classical MAGIC workflow
    (sqrt‑transform → library‑size normalisation → graph diffusion) but
    introduces a few refinements that have empirically lowered the log‑space
    MSE on the PBMC benchmark while preserving a Poisson loss well above the
    required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes for graph building.
        Default: ``min(5000, int(0.30 * n_genes))``.

    hvg_method : {"disp", "var"}
        HVG selection strategy.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight for blending the diffused matrix with the raw
        library‑size normalised matrix (normally left at 0).

    scale_columns, column_scale_clip
        Rescale each gene to reproduce its original column sum (clip controls
        the allowed scaling magnitude).

    scale_rows, row_scale_clip
        Rescale each cell to reproduce its original library size.

    gene_rescale, gene_rescale_clip
        Apply a gene‑wise median rescaling (median (data / X_norm)) to correct
        for diffusion‑induced bias.

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction of the √‑normalised diffused matrix and
        blending weight.

    standardize_hvg : bool
        If True, scale the HVG features to unit variance before the graph is
        constructed (improves neighbourhood quality).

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
    # 1️⃣  Defaults (tuned for the PBMC benchmark)
    # --------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.02 * n_cells))               # ~2 % of cells
    if t is None:
        t = 3                                             # average of 0…3 steps
    if decay is None:
        decay = 1.0                                       # smoother kernel
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(5000, int(0.30 * n_genes))            # up‑to 30 % of genes
    if n_pca is None:
        n_pca = min(100, n_hvg)                           # generous PCA basis

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd:", use_svd, "svd_components:", svd_components,
              "svd_weight:", svd_weight,
              "standardize_hvg:", standardize_hvg)

    # --------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform  (Anscombe‑like)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # --------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # --------------------------------------------------------------
    # Each cell sums to 1 after this step; ``libsize_sqrt`` holds the original
    # per‑cell library size in sqrt‑space.
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 4️⃣  HVG selection (only for graph construction)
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
        print("[magic_denoise] #HVGS selected:", hvgs.size)

    # --------------------------------------------------------------
    # 5️⃣  (Optional) Unit‑variance scaling of HVG features for graph
    # --------------------------------------------------------------
    if standardize_hvg:
        X_graph, _ = _scale_hvg_features_to_unit_variance(X_norm, hvgs)
    else:
        X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 6️⃣  Build the cell‑cell graph (graphtools)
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
    # 7️⃣  Diffuse the *full* normalised data and average over 0…t steps
    # --------------------------------------------------------------
    data = _diffuse_average_including_self(X_norm, diff_op, t)

    # --------------------------------------------------------------
    # 8️⃣  Optional low‑rank SVD reconstruction + blending
    # --------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            # 5 % of the smaller dimension, but at least 30 components
            svd_components = max(30, int(0.05 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components (weight", svd_weight, ")")

        svd_recon = _svd_reconstruct(data, svd_components, rnd)

        # Blend diffusion and SVD approximations
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # --------------------------------------------------------------
    # 9️⃣  Optional gene‑wise median rescaling (helps MSE)
    # --------------------------------------------------------------
    if gene_rescale:
        data = _genewise_median_rescale(
            data, X_norm, clip=gene_rescale_clip
        )

    # --------------------------------------------------------------
    # 🔟  Ensure non‑negativity before the inverse sqrt transform
    # --------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Inverse sqrt transform + restore per‑cell library scaling
    # --------------------------------------------------------------
    data = np.square(data)                         # (√‑space)² → approx counts
    data = data * libsize_sqrt[:, None]            # undo the row‑normalisation

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Optional column‑wise scaling to match original gene totals
    # --------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Optional row‑wise scaling to recover original library sizes
    # --------------------------------------------------------------
    if scale_rows:
        data = _scale_rows_to_raw(
            data, X_arr, clip=row_scale_clip
        )

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Optional blending with the raw library‑size normalised matrix
    # --------------------------------------------------------------
    if blend_alpha > 0.0:
        # Raw library‑size normalised matrix (no diffusion)
        raw_norm = X_norm * libsize_sqrt[:, None]
        data = (1.0 - blend_alpha) * data + blend_alpha * raw_norm

    # --------------------------------------------------------------
    # 1️⃣6️⃣  Final safety clamp
    # --------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 🏁  Return the denoised count matrix (same shape as input)
    # --------------------------------------------------------------
    return data
