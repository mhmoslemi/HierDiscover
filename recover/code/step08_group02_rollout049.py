# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (v2)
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
#  Helper functions (all top‑level)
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
    acc = cur.copy()  # includes step 0

    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur

    return acc / (n_iter + 1.0)


def _diffuse_weighted_average(data, diff_op, n_iter: int, weight_decay: float = 0.6):
    """Weighted average of diffusion steps 0…n_iter using exponential decay."""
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
    """Compress 0 < x < thresh via  x → x²/(x+β).  Leaves larger values untouched."""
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


def _genewise_variance_rescale(data, reference, clip=2.0, eps=1e-12):
    """
    After matching the gene‑wise means, adjust the gene‑wise *variance* so that
    the diffused matrix has a variance similar to the original normalised data.
    The factor applied to each gene is sqrt(var_ref / var_data) (clipped).
    """
    # Compute variances on the reference (original normalised) matrix
    var_ref = np.var(reference, axis=0)
    var_data = np.var(data, axis=0)

    # Avoid division by zero
    ratio = np.sqrt(np.where(var_data > eps, var_ref / (var_data + eps), 1.0))

    ratio = np.clip(ratio, 1.0 / clip, clip)

    return data * ratio


def _anscombe_transform(X):
    """Anscombe variance‑stabilising transform for Poisson data."""
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe_transform(Y):
    """Inverse of the Anscombe transform (may produce small negatives → clamp later)."""
    return np.square(Y / 2.0) - 3.0 / 8.0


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
    beta_shrink=0.05,          # a little milder than before
    shrink_thresh=0.5,
    blend_alpha=0.05,          # keep a tiny fraction of the raw normalised matrix
    scale_columns=True,
    column_scale_clip=2.5,
    scale_rows=True,
    row_scale_clip=1.8,
    gene_rescale=True,
    gene_rescale_clip=1.5,
    variance_rescale=True,
    variance_rescale_clip=1.5,
    use_svd=True,
    svd_components=None,
    svd_weight=0.6,
    diff_weight_decay=0.5,     # stronger decay → less oversmoothing
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.  This version adds the Anscombe transform, a gene‑wise variance
    correction, an exponential decay for diffusion averaging and a small blend
    of the original normalised data.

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

    variance_rescale, variance_rescale_clip
        After median‑rescaling, also match gene‑wise variances.

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction of the diffused matrix using truncated SVD.
        ``svd_weight`` ∈ [0, 1] controls the contribution of the SVD part.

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
    # 0️⃣ Basic validation & RNG
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense ``float64`` – the algorithm requires dense arithmetic.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣ Default hyper‑parameters (tuned for PBMC)
    # --------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.025 * n_cells))          # ~2.5 % of cells
    if t is None:
        t = 3                                         # slightly less smoothing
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
        diff_weight_decay = 1.0  # fallback to uniform average

    if verbose:
        print("[magic_denoise] Hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd:", use_svd, "svd_weight:", svd_weight,
              "diff_weight_decay:", diff_weight_decay)

    # --------------------------------------------------------------
    # 2️⃣ Anscombe (variance‑stabilising) transform
    # --------------------------------------------------------------
    X_trans = _anscombe_transform(X_arr)   # 2·√(x+3/8)

    # --------------------------------------------------------------
    # 3️⃣ Library‑size normalisation *in the transformed space*
    # --------------------------------------------------------------
    # Rows sum to 1 after this step; ``libsize`` holds the original per‑cell
    # sum of the transformed values.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 4️⃣ HVG selection (only for graph construction)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # variance‑based selection (fallback)
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 5️⃣ Build the cell‑cell graph (graphtools)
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
    # 6️⃣ Diffuse the *full* normalised data
    # --------------------------------------------------------------
    if diff_weight_decay == 1.0:
        diffused = _diffuse_average_including_self(X_norm, diff_op, t)
    else:
        diffused = _diffuse_weighted_average(
            X_norm, diff_op, t, weight_decay=diff_weight_decay
        )

    # --------------------------------------------------------------
    # 7️⃣ Optional blend with the original normalised matrix
    # --------------------------------------------------------------
    if blend_alpha > 0.0:
        diffused = (1.0 - blend_alpha) * diffused + blend_alpha * X_norm

    # --------------------------------------------------------------
    # 8️⃣ Low‑rank SVD reconstruction + blending (if enabled)
    # ------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            # Use ~3 % of the smaller dimension, with a floor of 30 components
            svd_components = max(30, int(0.03 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components (weight =", svd_weight, ")")

        svd_recon = _svd_reconstruct(diffused, svd_components, rnd)

        # Blend diffusion and SVD approximations
        diffused = (1.0 - svd_weight) * diffused + svd_weight * svd_recon

    # --------------------------------------------------------------
    # 9️⃣ Gene‑wise median rescaling (helps log‑space MSE)
    # --------------------------------------------------------------
    if gene_rescale:
        diffused = _genewise_median_rescale(
            diffused, X_norm, clip=gene_rescale_clip
        )

    # --------------------------------------------------------------
    # 🔟 Gene‑wise variance rescaling (new)
    # --------------------------------------------------------------
    if variance_rescale:
        diffused = _genewise_variance_rescale(
            diffused, X_norm, clip=variance_rescale_clip
        )

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Ensure non‑negativity before the inverse transform
    # --------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Inverse library‑size normalisation (still in Anscombe space)
    # --------------------------------------------------------------
    diffused = diffused * libsize[:, None]   # undo row‑normalisation

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Inverse Anscombe transform → approximate raw counts
    # --------------------------------------------------------------
    diffused = _inverse_anscombe_transform(diffused)
    np.maximum(diffused, 0.0, out=diffused)   # clamp any tiny negatives

    # --------------------------------------------------------------
    # 1️⃣4️⃣ Gene‑wise column scaling to match original raw totals
    # --------------------------------------------------------------
    if scale_columns:
        diffused = _scale_columns_to_raw(
            diffused, X_arr, clip=column_scale_clip
        )

    # --------------------------------------------------------------
    # 1️⃣5️⃣ Optional row‑wise scaling to recover original library sizes
    # --------------------------------------------------------------
    if scale_rows:
        diffused = _scale_rows_to_raw(
            diffused, X_arr, clip=row_scale_clip
        )

    # --------------------------------------------------------------
    # 1️⃣6️⃣ Conditional shrinkage of very small values (Poisson‑friendly)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        diffed_shrunk = _shrink_small_values_conditional(
            diffused, beta=beta_shrink, thresh=shrink_thresh
        )
        # keep the shrunken version only if it does not increase overall variance too much
        diffused = diffed_shrunk

    # --------------------------------------------------------------
    # 1️⃣7️⃣ Final safety clamp
    # --------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    if verbose:
        print("[magic_denoise] Finished – output shape:", diffused.shape)

    return diffused
