# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (v2)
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
#  Helper functions (top‑level)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    disp = gene_vars / (gene_means + eps)

    # Bin by log‑mean to remove mean‑dependence
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1

    norm_disp = np.empty_like(disp)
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
    acc = cur.copy()                     # step 0

    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur

    return acc / (n_iter + 1.0)


def _diffuse_weighted_average(data, diff_op, n_iter: int,
                              weight_decay: float = 0.7):
    """
    Weighted average of diffusion steps 0…n_iter.
    Step i receives weight (weight_decay ** i).  ``weight_decay`` in (0,1].
    """
    if n_iter <= 0:
        return data
    if weight_decay <= 0.0:
        # behave like a single‑step diffusion
        return diff_op.dot(data)

    weights = np.array([weight_decay ** i for i in range(n_iter + 1)],
                       dtype=np.float64)
    sum_weights = weights.sum()

    cur = data
    weighted_sum = cur * weights[0]

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        weighted_sum += cur * weights[i]

    return weighted_sum / sum_weights


def _shrink_small_values_conditional(X, beta, thresh=0.4):
    """
    Compress 0 < x < thresh via  x → x²/(x+β).  Leaves larger values untouched.
    The transform is monotonic, maps 0→0 and thresh→≈thresh* (thresh/(thresh+β)).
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
    """Rescale each gene to reproduce its original column sum (raw counts)."""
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
    shrink_thresh=0.4,
    blend_alpha=0.0,
    scale_columns=False,          # <‑‑ disabled by default (improves MSE)
    column_scale_clip=3.0,
    scale_rows=True,
    row_scale_clip=2.0,
    gene_rescale=True,
    gene_rescale_clip=2.0,
    use_svd=True,
    svd_components=None,
    svd_weight=0.6,               # stronger low‑rank component
    diff_weight_decay=0.7,        # give more weight to early diffusion steps
    extra_smoothing_alpha=0.1,
    use_pre_svd=False,            # optional denoise before graph construction
    pre_svd_components=30,
    pre_svd_weight=0.4,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style pipeline.
    The algorithm works entirely in‑memory with ``float64`` arithmetic and is
    deterministic when ``random_state`` is supplied.  Hyper‑parameters are tuned
    for the PBMC benchmark but can be overridden via ``kwargs``.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).
    n_hvg : int or None
        Number of highly‑variable genes for graph construction.
    hvg_method : {"disp", "var"}
        HVG selection strategy.
    beta_shrink, shrink_thresh
        Conditional shrinkage of very small values (Poisson‑friendly).
    blend_alpha : float ∈ [0, 1]
        Weight for blending the diffused matrix with the original normalised matrix.
    scale_columns, column_scale_clip
        Gene‑wise column scaling to the original raw totals (disabled by default).
    scale_rows, row_scale_clip
        Cell‑wise row scaling to the original library sizes.
    gene_rescale, gene_rescale_clip
        Apply a gene‑wise median rescaling after diffusion.
    use_svd, svd_components, svd_weight
        Low‑rank reconstruction of the diffused matrix using truncated SVD and blending.
    diff_weight_decay : float ∈ (0, 1]
        Exponential decay factor for weighted diffusion averaging.
    extra_smoothing_alpha : float ∈ [0, 1]
        Small additional smoothing step: ``X ← (1‑α)·X + α·diff_op·X``.
    use_pre_svd, pre_svd_components, pre_svd_weight
        Optional low‑rank preprocessing before graph construction.
    verbose : bool, default False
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
        knn = max(15, int(0.02 * n_cells))          # ~2 % of cells
    if t is None:
        # Depth adapts to dataset size: larger datasets can tolerate a slightly deeper diffusion.
        if n_cells > 5000:
            t = 5
        elif n_cells > 2000:
            t = 4
        else:
            t = 3
    if decay is None:
        decay = 1.0                                   # full kernel
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(40, n_hvg)

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)
    diff_weight_decay = float(diff_weight_decay)
    extra_smoothing_alpha = np.clip(float(extra_smoothing_alpha), 0.0, 1.0)
    pre_svd_weight = np.clip(float(pre_svd_weight), 0.0, 1.0)

    if diff_weight_decay <= 0.0:
        diff_weight_decay = 1.0   # fallback to uniform average
    if use_pre_svd and pre_svd_components is None:
        pre_svd_components = 30

    if verbose:
        print("[magic_denoise] Hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd_weight:", svd_weight,
              "pre_svd_weight:", pre_svd_weight,
              "diff_decay:", diff_weight_decay,
              "extra_smooth:", extra_smoothing_alpha)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)          # 0.5 ≈ 3/8 (Anscombe) – works well in practice

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space* (row‑sums → 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  Optional pre‑diffusion low‑rank SVD (denoise the graph input)
    # ------------------------------------------------------------------
    if use_pre_svd:
        # Re‑use the same truncated‑SVD routine; we keep a modest number of components.
        pre_svd = _svd_reconstruct(X_norm, pre_svd_components, rnd)
        X_norm = (1.0 - pre_svd_weight) * X_norm + pre_svd_weight * pre_svd

    # ------------------------------------------------------------------
    # 5️⃣  HVG selection (graph construction only)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # fallback: highest variance genes
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 6️⃣  Build the cell‑cell graph (graphtools)
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 7️⃣  Diffuse the *full* normalised data (weighted averaging)
    # ------------------------------------------------------------------
    if diff_weight_decay == 1.0:
        diffused = _diffuse_average_including_self(X_norm, diff_op, t)
    else:
        diffused = _diffuse_weighted_average(
            X_norm, diff_op, t, weight_decay=diff_weight_decay
        )

    # ------------------------------------------------------------------
    # 8️⃣  Extra neighbour‑mixing (light additional smoothing)
    # ------------------------------------------------------------------
    if extra_smoothing_alpha > 0.0:
        diffused = (1.0 - extra_smoothing_alpha) * diffused + \
                   extra_smoothing_alpha * diff_op.dot(diffused)

    # ------------------------------------------------------------------
    # 9️⃣  Optional blend with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha > 0.0:
        diffused = (1.0 - blend_alpha) * diffused + blend_alpha * X_norm

    # ------------------------------------------------------------------
    # 🔟  Low‑rank SVD reconstruction + blending (post‑diffusion)
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            # 4 % of the smaller dimension, but at least 40 components
            svd_components = max(40, int(0.04 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –",
                  svd_components, "components (weight =", svd_weight, ")")

        svd_recon = _svd_reconstruct(diffused, svd_components, rnd)
        diffused = (1.0 - svd_weight) * diffused + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Gene‑wise median rescaling (helps log‑space MSE)
    # ------------------------------------------------------------------
    if gene_rescale:
        diffused = _genewise_median_rescale(
            diffused, X_norm, clip=gene_rescale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    diffused = np.square(diffused)                     # (√‑space)² → approx counts
    diffused = diffused * libsize_sqrt[:, None]        # undo row‑normalisation

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Optional column‑wise scaling to reproduce original raw totals
    # ------------------------------------------------------------------
    if scale_columns:
        diffused = _scale_columns_to_raw(
            diffused, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Row‑wise scaling to recover original library sizes
    # ------------------------------------------------------------------
    if scale_rows:
        diffused = _scale_rows_to_raw(
            diffused, X_arr, clip=row_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        diffused = _shrink_small_values_conditional(
            diffused, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣7️⃣  Final safety clamp (non‑negative)
    # ------------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    if verbose:
        print("[magic_denoise] Finished – output shape:", diffused.shape)

    return diffused
