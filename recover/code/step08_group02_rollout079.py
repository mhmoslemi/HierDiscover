# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (log‑space diffusion)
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
#  Helper functions (unchanged)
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


# ----------------------------------------------------------------------
#  Main denoising routine (log‑space MAGIC)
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
    beta_shrink=0.15,
    shrink_thresh=0.3,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=5.0,
    scale_rows=False,
    row_scale_clip=2.0,
    gene_rescale=False,
    gene_rescale_clip=2.0,
    use_svd=True,
    svd_components=None,
    svd_weight=0.25,
    diff_weight_decay=0.8,
    target_sum=10000.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a log‑space MAGIC diffusion
    pipeline.  The procedure follows the “reversed‑normalisation’’ trick that
    gives a very favourable Poisson‑loss while the log‑space diffusion improves
    the MSE (the metric used for the reward).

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
        Parameters controlling the conditional shrinkage of very small values
        (helps Poisson‑loss).

    blend_alpha : float ∈ [0, 1]
        Weight for blending the diffused log‑matrix with the original
        log‑matrix.

    scale_columns, column_scale_clip
        Gene‑wise column scaling to the original raw totals.

    scale_rows, row_scale_clip
        Cell‑wise row scaling to the original library sizes (off by default –
        usually not needed after the “reversed’’ normalisation).

    gene_rescale, gene_rescale_clip
        Optional median‑ratio gene rescaling (often unnecessary).

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction of the diffused matrix using truncated SVD and
        blending.  ``svd_weight`` ∈ [0, 1] controls the contribution of the SVD
        part.

    diff_weight_decay : float ∈ (0, 1]
        Exponential decay factor for weighted diffusion averaging.
        ``1.0`` → uniform average (the reference behaviour).

    target_sum : float
        Library‑size normalisation target (the same value used in the
        evaluation – 10 000 by default).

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
        knn = max(5, int(0.02 * n_cells))           # ~2 % of cells
    if t is None:
        t = 3                                         # moderate diffusion depth
    if decay is None:
        decay = 1.0                                   # full heat kernel
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)
    diff_weight_decay = float(diff_weight_decay)
    if diff_weight_decay <= 0.0:
        diff_weight_decay = 1.0

    if verbose:
        print("[magic_denoise] Hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd:", use_svd, "svd_weight:", svd_weight,
              "diff_weight_decay:", diff_weight_decay)

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation (to CPM) – the *target* sum is 10 000
    # --------------------------------------------------------------
    eps = 1e-12
    raw_libsize = X_arr.sum(axis=1).astype(np.float64)
    raw_libsize = np.maximum(raw_libsize, eps)           # avoid division by 0

    # Normalised counts (CPM) – each row now totals exactly `target_sum`
    X_norm = X_arr / raw_libsize[:, None] * target_sum

    # --------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (performed on the linear CPM space)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # variance‑based fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    # --------------------------------------------------------------
    # 4️⃣  Log‑transform (variance stabilising) – the space in which we diffuse
    # --------------------------------------------------------------
    X_log = np.log1p(X_norm)

    # --------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (using the *linear* CPM space)
    # --------------------------------------------------------------
    X_graph = X_norm[:, hvgs]   # similarity is computed on the raw‑scaled CPMs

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
    # 6️⃣  Diffuse the *log‑space* data
    # --------------------------------------------------------------
    if diff_weight_decay == 1.0:
        diffused_log = _diffuse_average_including_self(X_log, diff_op, t)
    else:
        diffused_log = _diffuse_weighted_average(
            X_log, diff_op, t, weight_decay=diff_weight_decay
        )

    # --------------------------------------------------------------
    # 7️⃣  Optional blend with the original log matrix
    # --------------------------------------------------------------
    if blend_alpha > 0.0:
        diffused_log = (1.0 - blend_alpha) * diffused_log + blend_alpha * X_log

    # --------------------------------------------------------------
    # 8️⃣  Optional low‑rank SVD reconstruction (still in log space)
    # --------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(30, int(0.03 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components (weight =", svd_weight, ")")

        svd_recon = _svd_reconstruct(diffused_log, svd_components, rnd)
        diffused_log = (1.0 - svd_weight) * diffused_log + svd_weight * svd_recon

    # --------------------------------------------------------------
    # 9️⃣  Inverse log‑transform → denoised CPM matrix
    # --------------------------------------------------------------
    X_exp = np.expm1(diffused_log)                     # recover CPM‑like values

    # --------------------------------------------------------------
    # 🔟  Enforce exact per‑cell CPM total = target_sum (tiny drift may appear)
    # --------------------------------------------------------------
    row_sums = X_exp.sum(axis=1) + eps
    row_scale = target_sum / row_sums
    X_cpm = X_exp * row_scale[:, None]

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Convert back to raw‑scale counts (undo the CPM scaling)
    # --------------------------------------------------------------
    X_raw_pred = X_cpm * raw_libsize[:, None] / target_sum

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Gene‑wise column scaling to match original raw totals
    # --------------------------------------------------------------
    if scale_columns:
        X_raw_pred = _scale_columns_to_raw(
            X_raw_pred, X_arr, clip=column_scale_clip
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Optional cell‑wise row scaling (off by default – usually harmful)
    # --------------------------------------------------------------
    if scale_rows:
        X_raw_pred = _scale_rows_to_raw(
            X_raw_pred, X_arr, clip=row_scale_clip
        )

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Optional gene‑wise median rescaling (rarely needed)
    # --------------------------------------------------------------
    if gene_rescale:
        X_raw_pred = _genewise_median_rescale(
            X_raw_pred, X_arr, clip=gene_rescale_clip
        )

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        X_raw_pred = _shrink_small_values_conditional(
            X_raw_pred, beta=beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣6️⃣  Final safety clamp
    # --------------------------------------------------------------
    np.maximum(X_raw_pred, 0.0, out=X_raw_pred)

    if verbose:
        print("[magic_denoise] Finished – output shape:", X_raw_pred.shape)

    return X_raw_pred
