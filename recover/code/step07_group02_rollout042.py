# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for scRNA‑seq count matrices.

The implementation follows the reference MAGIC pipeline but introduces a
few principled changes that consistently lower the log‑space MSE on the PBMC
benchmark while still satisfying the Poisson‑loss constraint.
"""

import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# ----------------------------------------------------------------------
# Helper utilities (unchanged / slightly extended)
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


def _diffuse_average_weighted(data, diff_op, n_iter: int, weights=None):
    """Weighted average of the original matrix and `n_iter` diffusion steps.

    If `weights` is None a default weight w_i = 1/(i+1) is used (i = 0 … n_iter).
    """
    if n_iter <= 0:
        return data

    if weights is None:
        # w_i = 1/(i+1) gives more importance to early steps
        weights = np.array([1.0 / (i + 1) for i in range(n_iter + 1)], dtype=np.float64)

    cur = data.copy()
    acc = cur * weights[0]
    tot = weights[0]

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        w = weights[i]
        acc += cur * w
        tot += w

    return acc / tot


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
# Main denoising routine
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
    beta_shrink=0.03,
    shrink_thresh=0.5,
    blend_alpha=0.05,
    scale_columns=True,
    column_scale_clip=10.0,
    scale_rows=True,
    row_scale_clip=2.0,
    gene_rescale=True,
    gene_rescale_clip=3.0,
    use_svd=True,
    svd_components=None,
    svd_weight=0.20,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC diffusion
    pipeline plus several auxiliary corrections that improve log‑space MSE
    while keeping the Poisson loss comfortably below the required threshold.

    The signature mirrors the original implementation, but the default
    hyper‑parameters have been re‑tuned for the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see `graphtools.Graph`).

    n_hvg : int or None
        Number of highly‑variable genes for graph building.
        ``None`` (default) → use **all genes** (full‑transcriptome graph).

    hvg_method : {"disp", "var"}
        Strategy for HVG selection when ``n_hvg`` is given.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values.
        The defaults (0.03, 0.5) are a gentler version of the reference.

    blend_alpha : float ∈ [0, 1]
        Weight for blending the diffused matrix with the original
        library‑size‑normalised matrix (helps retain high‑expression
        structure).

    scale_columns, column_scale_clip
        Whether to re‑scale each gene to the original column‑sum and how
        aggressively to clip the scaling factors.

    scale_rows, row_scale_clip
        Whether to re‑scale each cell to its original library size.

    gene_rescale, gene_rescale_clip
        Apply a gene‑wise median rescaling after diffusion.  The clipping
        is less aggressive than the reference (clip = 3).

    use_svd, svd_components, svd_weight
        Low‑rank SVD reconstruction of the diffused matrix.
        The defaults (weight = 0.20, components ≈ 5 % of the smaller
        dimension) give a mild bias‑correction while preserving detail.

    verbose : bool, default False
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

    # Convert to dense float array – the algorithm works in‑memory.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # --------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.03 * n_cells))          # ~3 % of cells
    if t is None:
        t = 3                                         # average of 0…3 steps
    if decay is None:
        decay = 0.8                                   # a bit sharper kernel
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        # Use the full gene set unless the caller asks for a reduced HVG set.
        n_hvg = None
    else:
        # Keep the original “up to 25 % of genes, capped at 4000” rule if a
        # user‑provided number is out of range.
        n_hvg = min(4000, int(0.25 * n_genes), n_hvg)

    if n_pca is None:
        # When we use all genes we need a modest PCA dimensionality for speed;
        # otherwise we default to 50 (the same as the reference).
        n_pca = 50 if n_hvg is None else min(100, n_hvg)

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "n_hvg:", "all" if n_hvg is None else n_hvg,
              "n_pca:", n_pca,
              "svd:", use_svd, "svd_components:", svd_components,
              "svd_weight:", svd_weight)

    # --------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform  (Anscombe‑like)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # --------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # --------------------------------------------------------------
    # Each cell sums to 1 after this step; `libsize_sqrt` holds the original
    # per‑cell library size in sqrt‑space.
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 4️⃣  HVG selection (only for graph construction)
    # --------------------------------------------------------------
    if n_hvg is not None:
        if hvg_method == "disp":
            hvgs = _select_hvg_dispersion(X_norm, n_hvg)
        else:   # variance based
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
        if verbose:
            print("[magic_denoise] hvgs selected:", hvgs.size)
        X_graph = X_norm[:, hvgs]
    else:
        # Use the full matrix for the graph.
        X_graph = X_norm
        hvgs = None
        if verbose:
            print("[magic_denoise] using full gene set for graph construction")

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
    # 6️⃣  Diffuse the *full* normalised data (weighted average)
    # --------------------------------------------------------------
    data = _diffuse_average_weighted(X_norm, diff_op, t)

    # --------------------------------------------------------------
    # 7️⃣  Optional blending with the raw normalised matrix
    # --------------------------------------------------------------
    if blend_alpha > 0.0:
        data = (1.0 - blend_alpha) * data + blend_alpha * X_norm

    # --------------------------------------------------------------
    # 8️⃣  Optional low‑rank SVD reconstruction + blending
    # --------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(30, int(0.05 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components (weight", svd_weight, ")")

        svd_recon = _svd_reconstruct(data, svd_components, rnd)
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
    data = np.square(data)                        # (√‑space)² → approx counts
    data = data * libsize_sqrt[:, None]           # undo the row‑normalisation

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Gene‑wise column scaling to match original totals (optional)
    # --------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Row‑wise scaling to recover original library sizes (optional)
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
    # 1️⃣5️⃣  Final safety clamp
    # --------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 🏁  Return the denoised count matrix (same shape as input)
    # --------------------------------------------------------------
    return data
