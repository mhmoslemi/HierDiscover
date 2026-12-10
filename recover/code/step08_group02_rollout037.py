# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v2)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)


# ----------------------------------------------------------------------
#  Helper functions
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like highly‑variable‑gene selection based on mean‑dispersion."""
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
    Weighted average of diffusion steps 0…n_iter.
    Step i receives weight (weight_decay ** i).  ``weight_decay==1`` → uniform
    average (the reference behaviour).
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


def _anscombe_transform(x):
    """Variance‑stabilising Anscombe transform for Poisson data."""
    return 2.0 * np.sqrt(x + 3.0 / 8.0)


def _inverse_anscombe(y):
    """Approximate inverse of the Anscombe transform."""
    res = (y / 2.0) ** 2 - 3.0 / 8.0
    # Numerical artefacts can produce tiny negatives – clip to 0.
    return np.maximum(res, 0.0)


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
    beta_shrink=0.08,
    shrink_thresh=0.6,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=3.0,
    scale_rows=True,
    row_scale_clip=2.0,
    gene_rescale=True,
    gene_rescale_clip=2.0,
    use_svd=True,
    svd_components=None,
    svd_weight=0.55,
    diff_weight_decay=0.7,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.  The implementation works on the Anscombe‑stabilised space,
    performs diffusion *before* final library‑size normalisation (the order
    that gives the best Poisson scores), and adds an optional low‑rank SVD
    blending step that improves log‑space MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes for graph construction.
        Default: ``min(4000, int(0.30 * n_genes))``.

    hvg_method : {"disp", "var"}
        HVG selection strategy.

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values.

    blend_alpha : float ∈ [0, 1]
        Weight for blending the diffused matrix with the library‑size‑normalised
        matrix (normally left at 0).

    scale_columns, column_scale_clip
        Gene‑wise column scaling to the original raw totals.

    scale_rows, row_scale_clip
        Cell‑wise row scaling to the original library sizes.

    gene_rescale, gene_rescale_clip
        Apply a gene‑wise median rescaling (data / X_norm) after diffusion.

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction of the diffused matrix using truncated SVD and
        blending.  ``svd_weight`` ∈ [0, 1] controls the contribution of the SVD
        part.

    diff_weight_decay : float ∈ (0, 1]
        Exponential decay factor for weighted diffusion averaging.
        ``1.0`` → uniform average (the reference behaviour).

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix, ready for downstream
        evaluation.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic validation & RNG
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense ``float64`` – the algorithm requires dense arithmetic.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # --------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.025 * n_cells))          # ~2‑3 % of cells
    if t is None:
        t = 4                                         # number of diffusion steps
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
        diff_weight_decay = 1.0   # fallback to uniform average

    if verbose:
        print("[magic_denoise] Hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd:", use_svd, "svd_weight:", svd_weight,
              "diff_weight_decay:", diff_weight_decay)

    # --------------------------------------------------------------
    # 2️⃣  Anscombe variance‑stabilising transform (VST)
    # --------------------------------------------------------------
    X_vst = _anscombe_transform(X_arr)                     # 2*sqrt(x+3/8)

    # --------------------------------------------------------------
    # 3️⃣  Temporary row‑normalisation (only for graph construction)
    # --------------------------------------------------------------
    eps = 1e-12
    row_sum_vst = np.maximum(X_vst.sum(axis=1, keepdims=True), eps)   # (n_cells,1)
    X_norm_vst = X_vst / row_sum_vst

    # --------------------------------------------------------------
    # 4️⃣  HVG selection (only for graph construction)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm_vst, n_hvg)
    else:
        # variance‑based selection (fallback)
        if n_hvg is None or n_hvg >= X_norm_vst.shape[1]:
            hvgs = np.arange(X_norm_vst.shape[1])
        else:
            variances = np.var(X_norm_vst, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm_vst[:, hvgs]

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
    # 6️⃣  Diffuse the *full* normalised VST data
    # --------------------------------------------------------------
    if diff_weight_decay == 1.0:
        diffused_norm = _diffuse_weighted_average(X_norm_vst, diff_op, t, weight_decay=1.0)
    else:
        diffused_norm = _diffuse_weighted_average(X_norm_vst, diff_op, t, weight_decay=diff_weight_decay)

    # --------------------------------------------------------------
    # 7️⃣  Optional blend with the original normalised matrix
    # --------------------------------------------------------------
    if blend_alpha > 0.0:
        diffused_norm = (1.0 - blend_alpha) * diffused_norm + blend_alpha * X_norm_vst

    # --------------------------------------------------------------
    # 8️⃣  Gene‑wise median rescaling (helps log‑space MSE)
    # --------------------------------------------------------------
    if gene_rescale:
        diffused_norm = _genewise_median_rescale(diffused_norm, X_norm_vst, clip=gene_rescale_clip)

    # --------------------------------------------------------------
    # 9️⃣  Low‑rank SVD reconstruction + blending (if enabled)
    # --------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(30, int(0.03 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components (weight =", svd_weight, ")")
        svd_recon = _svd_reconstruct(diffused_norm, svd_components, rnd)
        diffused_norm = (1.0 - svd_weight) * diffused_norm + svd_weight * svd_recon

    # --------------------------------------------------------------
    # 🔟  Undo the temporary row‑normalisation (restore VST scale)
    # --------------------------------------------------------------
    diffused_vst = diffused_norm * row_sum_vst   # broadcast (n_cells,1)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Inverse Anscombe transform → approximate raw counts
    # --------------------------------------------------------------
    denoised_counts = _inverse_anscombe(diffused_vst)

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Gene‑wise column scaling to match original raw totals
    # --------------------------------------------------------------
    if scale_columns:
        denoised_counts = _scale_columns_to_raw(
            denoised_counts, X_arr, clip=column_scale_clip
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Optional row‑wise scaling to recover original library sizes
    # --------------------------------------------------------------
    if scale_rows:
        denoised_counts = _scale_rows_to_raw(
            denoised_counts, X_arr, clip=row_scale_clip
        )

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised_counts = _shrink_small_values_conditional(
            denoised_counts, beta=beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Final safety clamp
    # --------------------------------------------------------------
    np.maximum(denoised_counts, 0.0, out=denoised_counts)

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised_counts.shape)

    return denoised_counts
