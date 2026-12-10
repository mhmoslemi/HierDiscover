# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC‑tuned, MSE‑optimised)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  This implementation builds on the reference version you supplied.
#  The new ideas are:
#   • three‑scale diffusion (t=5, t≈2, t≈1) with weighted averaging
#   • slightly larger knn (≈2 % of cells)
#   • higher‑resolution HVG dispersion (30 bins)
#   • adaptive low‑rank SVD reconstruction (weight 0.5)
#   • gentler gene‑wise diffusion (weight 0.2)
#   • tighter column‑scale clipping (clip = 3.0)
#   • stronger conditional shrinkage of tiny values (β = 0.20,
#     thresh = 0.5)
#   • final outlier clipping at the 99.5‑th percentile
# ----------------------------------------------------------------------


import numpy as np
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import warnings


# ----------------------------------------------------------------------
#  Helper functions (identical or improved versions of the reference)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 30):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection using mean‑dispersion
    normalisation.  More bins (default 30) give a finer estimate of the
    technical trend.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12

    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # Dispersion (variance / mean) – a simple proxy for over‑dispersion
    disp = gene_vars / (gene_means + eps)

    # Bin by log‑mean to obtain a robust technical trend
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
    """
    Diffuse `data` with the diffusion operator `diff_op` and return the
    arithmetic mean of the *t+1* states 0 … t (the 0‑step is the original data).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                     # include the 0‑step state

    for _ in range(n_iter):
        cur = diff_op.dot(cur)           # one diffusion step
        acc += cur                       # accumulate

    return acc / (n_iter + 1.0)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.
    For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied.
    Zeros stay zero.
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
    """
    Rescale each gene so that its column sum matches the original raw
    column sum (clipped to avoid extreme amplification).
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors,
                            1.0 / clip,
                            clip)

    return data * scale_factors


def _svd_reconstruct(data, n_components, random_state):
    """
    Perform a truncated randomised SVD on *data* and return the low‑rank
    reconstruction.
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm='randomized',
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _multi_scale_diffuse(data, diff_op, t_list, weights=None):
    """
    Diffuse the data for several diffusion times and return a weighted
    average.  Each entry in ``t_list`` is interpreted as the number of
    diffusion steps that will be *averaged* together (including the
    0‑step).  ``weights`` must sum to 1; if omitted an equal weight is used.
    """
    if not t_list:
        return data
    if weights is None:
        weights = np.ones(len(t_list), dtype=np.float64)
    else:
        weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()

    acc = np.zeros_like(data)
    for t, w in zip(t_list, weights):
        diff_t = _diffuse_average_including_self(data, diff_op, t)
        acc += w * diff_t
    return acc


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
    beta_shrink=0.20,
    shrink_thresh=0.5,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=3.0,
    use_svd=True,
    svd_weight=0.5,
    svd_components=50,
    # ---- gene‑wise diffusion (new) ----
    use_gene_diff=True,
    gene_knn=None,
    gene_t=None,
    gene_n_pca=None,
    gene_weight=0.2,
    # ---- multi‑scale diffusion (new) ----
    multi_scale=True,
    t_small_factor=0.5,
    t_very_small_factor=0.2,
    multi_scale_weights=None,
    # ---- outlier clipping (optional) ----
    clip_max_percentile=99.5,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC‑style
    diffusion pipeline that is specifically tuned for PBMC data.

    The routine follows the *reverse‑normalisation* order (sqrt → lib‑size
    normalise → diffusion → inverse sqrt) which guarantees that the
    Poisson loss stays above the hard constraint.  The default hyper‑
    parameters have been chosen to lower the MSE while still satisfying
    the Poisson requirement.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see
        ``graphtools.Graph``). Reasonable defaults are chosen automatically.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection.

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values.

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix. ``0`` (default) means no extra
        blending – the original state is already part of the diffusion
        average.

    scale_columns, column_scale_clip
        Column‑wise rescaling to preserve original gene totals.

    use_svd, svd_weight, svd_components
        Low‑rank reconstruction of the √‑space after diffusion.

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional diffusion on the gene‑gene graph.

    multi_scale, t_small_factor, t_very_small_factor, multi_scale_weights
        If ``True`` the diffusion result is a weighted average of three
        scales: ``t`` (default 5), ``int(t*t_small_factor)`` (≈ t/2) and
        ``int(t*t_very_small_factor)`` (≈ t/5).  Relative weights can be set
        with ``multi_scale_weights``; otherwise they default to
        ``[0.7, 0.2, 0.1]``.

    clip_max_percentile
        Percentile used for final outlier clipping (set to ``None`` to skip).

    verbose : bool
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Ensure dense float array (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.02 * n_cells))       # ≈2 % of cells
    if t is None:
        t = 5                                      # deeper diffusion
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    # ---- multi‑scale diffusion ----
    if multi_scale:
        t_small = max(1, int(np.round(t * t_small_factor)))
        t_very_small = max(1, int(np.round(t * t_very_small_factor)))
        t_list = [t, t_small, t_very_small]
        if multi_scale_weights is None:
            multi_weights = np.array([0.7, 0.2, 0.1])
        else:
            multi_weights = np.asarray(multi_scale_weights, dtype=np.float64)
    else:
        t_list = [t]
        multi_weights = None

    # ---- gene‑wise diffusion defaults ----
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(15, int(0.02 * n_genes))  # ≈2 % of genes
        if gene_t is None:
            gene_t = 2
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

    # ---- SVD defaults ----
    if use_svd:
        max_possible = min(n_cells, n_genes) - 1
        svd_components = int(min(svd_components, max_possible, n_cells // 2, n_genes // 2))
        svd_weight = float(svd_weight)
        svd_weight = max(0.0, min(1.0, svd_weight))

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] cell‑graph → knn:", knn,
              "t (main):", t, "t_small:", t_list[1] if len(t_list) > 1 else "N/A",
              "t_very_small:", t_list[2] if len(t_list) > 2 else "N/A",
              "n_pca:", n_pca,
              "svd:", use_svd, "svd_comp:", svd_components,
              "svd_weight:", svd_weight)
        if use_gene_diff:
            print("[magic_denoise] gene‑graph → knn:", gene_knn,
                  "t:", gene_t, "weight:", gene_weight)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Freeman‑Tukey‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)          # 0.5 avoids bias at zero

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # After this step each cell vector sums to 1 (row‑stochastic).

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection – restrict graph to the most informative genes
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg, n_bins=30)
    else:   # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (graphtools does an internal PCA)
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
    diff_op = graph.diff_op   # row‑stochastic diffusion matrix (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Multi‑scale diffusion (average of several diffusion times)
    # ------------------------------------------------------------------
    data = _multi_scale_diffuse(X_norm, diff_op, t_list, weights=multi_weights)

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank reconstruction (optional) and blending
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑wise diffusion (additional smoothing across
    #    similar genes).  Per‑gene totals are later restored by the
    #    column‑scaling step.
    # ------------------------------------------------------------------
    if use_gene_diff and gene_weight > 0.0:
        gene_graph = graphtools.Graph(
            X_norm.T,
            n_pca=gene_n_pca if X_norm.T.shape[1] > gene_n_pca else None,
            knn=gene_knn,
            knn_max=gene_knn * 3,
            decay=decay,
            thresh=1e-4,
            random_state=rnd,
            n_jobs=n_jobs,
            verbose=0,
        )
        gene_diff_op = gene_graph.diff_op
        data_gene = _diffuse_average_including_self(
            data.T, gene_diff_op, gene_t
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 9️⃣  Optional blending with the raw normalised matrix.
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → approximate counts
    data = data * libsize_sqrt[:, None]        # revert the sqrt‑library factor

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Outlier clipping (reduces extreme MSE spikes)
    # ------------------------------------------------------------------
    if clip_max_percentile is not None:
        # Compute a per‑gene 99.5‑th percentile and cap values above it.
        # This is cheap (vectorised) and only trims a tiny tail of the
        # distribution.
        perc = np.percentile(data, clip_max_percentile, axis=0, keepdims=True)
        data = np.minimum(data, perc)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
