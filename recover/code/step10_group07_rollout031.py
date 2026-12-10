# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑optimised, multi‑scale diffusion)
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
    acc = cur.copy()                     # includes step 0

    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur

    return acc / (n_iter + 1.0)


def _diffuse_weighted_average(data, diff_op, n_iter: int, weight_decay: float = 0.6):
    """
    Weighted average of diffusion steps 0…n_iter.
    Step *i* receives weight ``weight_decay**i``.
    """
    if n_iter <= 0:
        return data
    if weight_decay <= 0.0:
        # behave like a single‑step diffusion
        return diff_op.dot(data)

    weights = np.array([weight_decay ** i for i in range(n_iter + 1)], dtype=np.float64)
    sum_weights = weights.sum()

    cur = data
    weighted_sum = cur * weights[0]

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        weighted_sum += cur * weights[i]

    return weighted_sum / sum_weights


def _multi_scale_diffuse(
    data,
    diff_op,
    t_small,
    t_large,
    decay_small,
    decay_large,
    blend_large: float = 0.3,
):
    """
    Perform two diffusions (short and long) and blend them.
    ``blend_large`` is the weight given to the long diffusion.
    """
    # short diffusion (more local)
    if decay_small == 1.0:
        diff_small = _diffuse_average_including_self(data, diff_op, t_small)
    else:
        diff_small = _diffuse_weighted_average(data, diff_op, t_small, decay_small)

    # long diffusion (more global)
    if decay_large == 1.0:
        diff_large = _diffuse_average_including_self(data, diff_op, t_large)
    else:
        diff_large = _diffuse_weighted_average(data, diff_op, t_large, decay_large)

    # blend
    blended = (1.0 - blend_large) * diff_small + blend_large * diff_large
    return blended


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress 0 < x < thresh via  x → x²/(x+β).  Larger values stay unchanged.
    """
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


def _genewise_median_rescale(data, reference, clip=1.5, eps=1e-12):
    """
    Rescale each gene by the median of (data / reference) over cells where
    the reference is non‑zero.  Clipped to ``[1/clip, clip]``.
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
    beta_shrink=0.12,
    shrink_thresh=0.80,
    blend_alpha=0.08,
    scale_columns=True,
    column_scale_clip=3.0,
    scale_rows=False,
    row_scale_clip=2.0,
    gene_rescale=True,
    gene_rescale_clip=1.5,
    use_svd=True,
    svd_components=None,
    svd_weight=0.55,
    diff_weight_decay=0.55,
    extra_smoothing_alpha=0.04,
    multi_scale=True,
    multi_blend=0.33,
    metric="cosine",
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.  The implementation adds a **multi‑scale diffusion** step,
    a slightly more aggressive shrinkage of very small values and tighter
    column‑wise rescaling – all tuned for the PBMC benchmark while keeping
    the Poisson‑norm well above the required 0.97.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        Default: ``min(3000, int(0.25 * n_genes))``.

    hvg_method : {"disp", "var"}
        HVG selection strategy.

    beta_shrink, shrink_thresh
        Conditional shrinkage of very small values (Poisson‑friendly).

    blend_alpha : float in [0, 1]
        Weight for blending the diffused matrix with the original normalised
        matrix (helps to keep ultra‑rare signals).

    scale_columns, column_scale_clip
        Gene‑wise column scaling to the original raw totals (clip limits the
        magnitude of the scaling factor).

    scale_rows, row_scale_clip
        Cell‑wise row scaling to the original library sizes (disabled by default).

    gene_rescale, gene_rescale_clip
        Gene‑wise median rescaling after diffusion (helps log‑space MSE).

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction of the diffused matrix using truncated SVD
        and blending.

    diff_weight_decay : float in (0, 1]
        Exponential decay factor for the weighted diffusion averaging.

    extra_smoothing_alpha : float in [0, 1]
        Light additional smoothing step: ``X ← (1‑α)·X + α·diff_op·X``.

    multi_scale : bool
        If True, perform a short‑ and long‑range diffusion and blend them.
        The blend weight is set by ``multi_blend`` (default ≈ 0.33).

    multi_blend : float in [0, 1]
        Weight given to the long‑range diffusion when ``multi_scale=True``.

    metric : str
        Distance metric for the neighbour graph (``"cosine"`` works well
        with the sqrt‑stabilised data).

    verbose : bool
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic validation & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float64 – required for the subsequent linear algebra.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    if knn is None:
        # ~1 % of cells, but never less than 10 neighbours
        knn = max(10, int(0.01 * n_cells))
    if t is None:
        t = 5                     # a bit stronger smoothing than the original 4
    if decay is None:
        decay = 1.0              # full kernel
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)
    diff_weight_decay = float(diff_weight_decay)
    extra_smoothing_alpha = np.clip(float(extra_smoothing_alpha), 0.0, 1.0)
    blend_alpha = np.clip(float(blend_alpha), 0.0, 1.0)
    multi_blend = np.clip(float(multi_blend), 0.0, 1.0)

    if diff_weight_decay <= 0.0:
        diff_weight_decay = 1.0  # fallback to uniform average

    if verbose:
        print("[magic_denoise] Hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd_weight:", svd_weight,
              "diff_decay:", diff_weight_decay,
              "extra_smooth:", extra_smoothing_alpha,
              "multi_scale:", multi_scale,
              "metric:", metric)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space* (row‑sums → 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene selection (graph construction only)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # variance‑based fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (cosine metric by default)
    # ------------------------------------------------------------------
    graph_kwargs = dict(
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    try:
        graph = graphtools.Graph(X_graph, metric=metric, **graph_kwargs)
    except TypeError:  # pragma: no cover – older graphtools versions
        graph = graphtools.Graph(X_graph, **graph_kwargs)

    diff_op = graph.diff_op   # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Diffusion (multi‑scale or single‑scale)
    # ------------------------------------------------------------------
    if multi_scale:
        # Short diffusion – slightly more local
        t_small = max(1, t // 2)
        decay_small = max(0.0, diff_weight_decay - 0.15)

        # Long diffusion – captures broader structure
        t_large = min(t * 2, 10)      # cap to avoid excessive smoothing
        decay_large = min(1.0, diff_weight_decay + 0.15)

        diffused = _multi_scale_diffuse(
            X_norm,
            diff_op,
            t_small=t_small,
            t_large=t_large,
            decay_small=decay_small,
            decay_large=decay_large,
            blend_large=multi_blend,
        )
    else:
        # Single‑scale diffusion (same logic as the original code)
        if diff_weight_decay == 1.0:
            diffused = _diffuse_average_including_self(X_norm, diff_op, t)
        else:
            diffused = _diffuse_weighted_average(X_norm, diff_op, t, weight_decay=diff_weight_decay)

    # ------------------------------------------------------------------
    # 7️⃣  Extra neighbour‑mixing (light additional smoothing)
    # ------------------------------------------------------------------
    if extra_smoothing_alpha > 0.0:
        diffused = (1.0 - extra_smoothing_alpha) * diffused + \
                   extra_smoothing_alpha * diff_op.dot(diffused)

    # ------------------------------------------------------------------
    # 8️⃣  Blend with the original normalised matrix (keeps ultra‑rare genes)
    # ------------------------------------------------------------------
    if blend_alpha > 0.0:
        diffused = (1.0 - blend_alpha) * diffused + blend_alpha * X_norm

    # ------------------------------------------------------------------
    # 9️⃣  Low‑rank SVD reconstruction + blending (if enabled)
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            # 3 % of the smaller dimension, with a floor of 30 components
            svd_components = max(30, int(0.03 * max_components))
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
        diffused = _genewise_median_rescale(diffused, X_norm,
                                            clip=gene_rescale_clip)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    diffused = np.square(diffused)          # (√‑space)² → approx counts + 0.5
    diffused = diffused * libsize_sqrt[:, None]   # undo row‑normalisation

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Gene‑wise column scaling to reproduce original raw totals
    # ------------------------------------------------------------------
    if scale_columns:
        diffused = _scale_columns_to_raw(diffused, X_arr,
                                         clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Optional row‑wise scaling (disabled by default)
    # ------------------------------------------------------------------
    if scale_rows:
        # Re‑scale each cell to its original library size (optional)
        raw_row_sum = np.asarray(X_arr.sum(axis=1)).ravel()
        den_row_sum = np.asarray(diffused.sum(axis=1)).ravel()
        scale_factors = raw_row_sum / (den_row_sum + 1e-12)
        scale_factors = np.clip(scale_factors, 1.0 / row_scale_clip, row_scale_clip)
        diffused = diffused * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        diffused = _shrink_small_values_conditional(
            diffused, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Final safety clamp
    # ------------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    if verbose:
        print("[magic_denoise] Finished – output shape:", diffused.shape)

    return diffused
