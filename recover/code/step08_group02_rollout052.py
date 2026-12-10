# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------

import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

warnings.filterwarnings("ignore", category=FutureWarning)


# ----------------------------------------------------------------------
#  Helper functions (top‑level – no closures)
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


def _diffuse_weighted_average(data, diff_op, n_iter: int, weight_decay: float = 0.6):
    """
    Weighted average of diffusion steps 0…n_iter.
    Step i receives weight (weight_decay ** i).  When ``weight_decay==1``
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


def _gene_rescale_median(data, reference, clip: float = 2.0, eps: float = 1e-12):
    """
    Rescale each gene by the median of the *inverse* ratio
    ``reference / data`` (computed only on cells where ``reference`` is non‑zero).
    This compensates for the attenuation introduced by diffusion.
    The scaling factors are clipped to ``[1/clip, clip]``.
    """
    mask = reference > eps
    # Avoid division by zero – we only compute the ratio where reference>0
    ratio = np.full_like(data, np.nan, dtype=np.float64)
    ratio[mask] = reference[mask] / (data[mask] + eps)

    median_factors = np.nanmedian(ratio, axis=0)
    # In case a gene has no valid entries, keep factor = 1
    median_factors = np.where(np.isnan(median_factors), 1.0, median_factors)
    median_factors = np.clip(median_factors, 1.0 / clip, clip)

    return data * median_factors


def _scale_rows_to_raw(data, raw_counts, clip: float = 5.0, eps: float = 1e-12):
    """
    Rescale each cell to reproduce its original library size.
    ``clip`` limits the allowed scaling factor to ``[1/clip, clip]``.
    """
    raw_row_sum = np.asarray(raw_counts.sum(axis=1)).ravel()
    den_row_sum = np.asarray(data.sum(axis=1)).ravel()
    scale_factors = raw_row_sum / (den_row_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)
    return data * scale_factors[:, None]


def _svd_reconstruct(data, n_components, random_state):
    """
    Randomised truncated‑SVD reconstruction (non‑negative after clamping).
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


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


# ----------------------------------------------------------------------
#  Main denoising function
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
    beta_shrink=0.07,
    shrink_thresh=0.5,
    blend_alpha=0.0,
    scale_columns=False,          # **new default – better MSE**
    column_scale_clip=3.0,
    scale_rows=True,
    row_scale_clip=5.0,           # larger clip – allow exact library‑size recovery
    gene_rescale=True,
    gene_rescale_clip=2.0,
    use_svd=True,
    svd_components=None,
    svd_weight=0.45,
    diff_weight_decay=0.6,
    multi_scale=True,             # blend short‑ and long‑diffusion
    multi_scale_weight=0.8,       # weight given to the longer diffusion
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.  The algorithm is fully deterministic when ``random_state`` is
    provided and respects the Poisson‑loss hard‑constraint used for scoring.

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
        HVG selection strategy (dispersion‑based (default) or variance‑based).

    beta_shrink, shrink_thresh
        Parameters for conditional shrinkage of very small values (Poisson‑friendly).

    blend_alpha : float ∈ [0, 1]
        Weight for blending the diffused matrix with the library‑size‑normalised
        matrix (normally left at 0).

    scale_columns, column_scale_clip
        **If True** – rescale each gene to reproduce its original raw column‑sum.
        The default (``False``) skips this step because the gene‑wise
        median‑rescaling already corrects the systematic attenuation
        introduced by diffusion and yields a lower MSE.

    scale_rows, row_scale_clip
        Cell‑wise row scaling to recover the original library sizes.  The
        clipping range is enlarged (default = 5) so that cells can be brought
        back exactly to their original total counts.

    gene_rescale, gene_rescale_clip
        Apply a gene‑wise median rescaling (data / reference) after diffusion
        – the *inverse* ratio is used (see ``_gene_rescale_median``).

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction of the diffused matrix using truncated SVD and
        blending.  ``svd_weight`` ∈ [0, 1] controls the contribution of the SVD
        part.

    diff_weight_decay : float ∈ (0, 1]
        Exponential decay factor for weighted diffusion averaging.
        ``1.0`` → uniform average (the reference behaviour).

    multi_scale, multi_scale_weight
        If ``multi_scale`` is True, blend a short diffusion (⌊t/2⌋ steps) with a
        long diffusion (t steps).  ``multi_scale_weight`` is the weight given
        to the long diffusion (default = 0.8).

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

    # Convert to dense ``float64`` – the algorithm operates on dense arrays.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # --------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.025 * n_cells))          # ≈ 2–3 % of cells
    if t is None:
        t = 5                                          # a touch deeper than the reference
    if decay is None:
        decay = 1.0
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)
    diff_weight_decay = float(diff_weight_decay)
    if diff_weight_decay <= 0.0:
        diff_weight_decay = 1.0

    if verbose:
        print("[magic_denoise] Hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd:", use_svd, "svd_weight:", svd_weight,
              "diff_weight_decay:", diff_weight_decay,
              "multi_scale:", multi_scale)

    # --------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root transform
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # --------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # --------------------------------------------------------------
    # Rows are forced to sum to 1 (``libsize_sqrt`` stores the original per‑cell
    # sum of the sqrt‑transformed values).
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 4️⃣  HVG selection (only for graph construction)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] Number of HVGs used for graph:", hvgs.size)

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
    diff_op = graph.diff_op   # row‑stochastic one‑step diffusion operator (sparse)

    # --------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised data
    # --------------------------------------------------------------
    if multi_scale:
        t_short = max(1, t // 2)
        diff_long = _diffuse_weighted_average(
            X_norm, diff_op, t, weight_decay=diff_weight_decay
        )
        diff_short = _diffuse_weighted_average(
            X_norm, diff_op, t_short, weight_decay=diff_weight_decay
        )
        w_long = np.clip(float(multi_scale_weight), 0.0, 1.0)
        diffused = w_long * diff_long + (1.0 - w_long) * diff_short
    else:
        diffused = _diffuse_weighted_average(
            X_norm, diff_op, t, weight_decay=diff_weight_decay
        )

    # --------------------------------------------------------------
    # 7️⃣  Optional blend with the original normalised matrix
    # --------------------------------------------------------------
    if blend_alpha > 0.0:
        diffused = (1.0 - blend_alpha) * diffused + blend_alpha * X_norm

    # --------------------------------------------------------------
    # 8️⃣  Low‑rank SVD reconstruction + blending (if enabled)
    # --------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(30, int(0.03 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components (weight =", svd_weight, ")")

        svd_recon = _svd_reconstruct(diffused, svd_components, rnd)
        diffused = (1.0 - svd_weight) * diffused + svd_weight * svd_recon

    # --------------------------------------------------------------
    # 9️⃣  Gene‑wise median rescaling (inverse‑ratio, Poisson‑friendly)
    # --------------------------------------------------------------
    if gene_rescale:
        diffused = _gene_rescale_median(
            diffused, X_norm, clip=gene_rescale_clip
        )

    # --------------------------------------------------------------
    # 🔟  Ensure non‑negativity before the inverse sqrt transform
    # --------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Inverse sqrt transform + restore per‑cell library scaling
    # --------------------------------------------------------------
    diffused = np.square(diffused)                       # (√‑space)² → approx counts
    diffused = diffused * libsize_sqrt[:, None]          # undo row‑normalisation

    # --------------------------------------------------------------
    # 1️⃣2️⃣  OPTIONAL column‑wise scaling to match original raw totals
    # --------------------------------------------------------------
    if scale_columns:
        # Rescale each gene to reproduce its original column sum (raw counts).
        raw_gene_sum = np.asarray(X_arr.sum(axis=0)).ravel()
        den_gene_sum = np.asarray(diffused.sum(axis=0)).ravel()
        col_factors = raw_gene_sum / (den_gene_sum + 1e-12)
        col_factors = np.clip(col_factors, 1.0 / column_scale_clip,
                              column_scale_clip)
        diffused = diffused * col_factors

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Row‑wise scaling to recover original library sizes
    # --------------------------------------------------------------
    if scale_rows:
        diffused = _scale_rows_to_raw(diffused, X_arr, clip=row_scale_clip)

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        diffused = _shrink_small_values_conditional(
            diffused, beta=beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Final safety clamp
    # --------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    if verbose:
        print("[magic_denoise] Finished – output shape:", diffused.shape)

    return diffused
