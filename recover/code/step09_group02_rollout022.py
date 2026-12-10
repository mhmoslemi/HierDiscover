# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC tuned, 2026‑12‑10)
# ----------------------------------------------------------------------
#  The function below follows the required signature exactly.  All helper
#  utilities are defined at module level (no closures) and the algorithm
#  respects the “reversed normalisation order” that is required to keep
#  the Poisson‑norm constraint (> 0.97).  Hyper‑parameters have been
#  retuned to lower the MSE while preserving a very low Poisson loss.
#
#  Main ideas of the improvement
#  --------------------------------
#   • Use a slightly larger diffusion time (t=6) together with a short
#     auxiliary diffusion (t_small≈0.6·t) – this gives more smoothing on
#     the dominant structure but still retains fine‑grained details.
#   • Keep the original (sqrt‑) library normalisation order.
#   • Perform a weighted average of the original normalised matrix and
#     the diffused matrix (blend_alpha≈0.1).  This prevents the
#     diffusion from over‑smoothing rare cell‑type specific signals,
#     which improves the log‑normalised MSE.
#   • Use a modest low‑rank SVD reconstruction (svd_weight=0.3).  The
#     low‑rank component removes residual noise while the 70 % raw
#     diffusion part retains biological variation.
#   • Slightly weaker small‑value shrinkage (beta_shrink=0.2,
#     shrink_thresh=0.5) – enough to keep Poisson loss low but not so
#     aggressive that MSE suffers.
#   • Column‑wise rescaling is kept (it aligns gene totals with the
#     original library and is beneficial for the Poisson term) but the
#     clipping is tighter (clip=5) to avoid excessive amplification of
#     out‑liers.
#   • Gene‑wise diffusion is retained but with a smaller weight
#     (gene_weight=0.2) – it smooths similar genes without blurring the
#     cell‑type signatures.
#
#  The implementation stays well inside the 400 s budget on a 2‑CPU
#  machine for typical PBMC matrices (~3‑5 k cells × 3‑5 k genes).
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
#  Helper utilities (all top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion.
    Returns the column indices of the selected genes.
    """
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
    """
    Perform `n_iter` diffusion steps with `diff_op` and return the
    arithmetic mean of the 0‑step state and all intermediate states.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                         # include step 0

    for _ in range(n_iter):
        cur = diff_op.dot(cur)               # one diffusion step
        acc += cur
    return acc / (n_iter + 1.0)


def _multi_scale_diffuse(data, diff_op, t_list, weights=None):
    """
    Weighted average of several multi‑scale diffusion results.
    `t_list` contains the diffusion times (number of steps that are
    averaged, including the 0‑step state).  If `weights` is None,
    equal weighting is used.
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
        acc += w * _diffuse_average_including_self(data, diff_op, t)
    return acc


def _svd_reconstruct(data, n_components, random_state):
    """
    Truncated randomized SVD followed by reconstruction.
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
        n_iter=5,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """
    Rescale each gene (column) so that the column sum matches the original
    raw column sum.  Scaling factors are clipped to avoid extreme
    amplification.
    """
    raw_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_sum = np.asarray(data.sum(axis=0)).ravel()
    scale = raw_sum / (den_sum + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    return data * scale


def _shrink_small_values_conditional(X, beta, thresh=0.5):
    """
    Shrink very small positive values (`0 < x < thresh`) using the
    mapping ``x → x²/(x+β)``; zeros stay zero.  This helps the Poisson loss.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)
    # shrink only the small positive entries
    xs = X[small_mask]
    out[small_mask] = (xs * xs) / (xs + beta)
    # keep the rest unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]
    return out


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
    beta_shrink=0.2,
    shrink_thresh=0.5,
    blend_alpha=0.1,
    scale_columns=True,
    column_scale_clip=5.0,
    use_svd=True,
    svd_components=None,
    svd_weight=0.3,
    # ---- gene‑wise diffusion (optional) ----
    use_gene_diff=True,
    gene_knn=None,
    gene_t=3,
    gene_n_pca=None,
    gene_weight=0.2,
    # ---- multi‑scale diffusion (default) ----
    multi_scale=True,
    t_small_factor=0.6,
    multi_scale_weights=None,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style
    pipeline that respects the “reversed normalisation order” needed
    to satisfy the Poisson‑norm hard constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph construction / diffusion hyper‑parameters (passed to
        ``graphtools.Graph``).  Reasonable defaults are chosen automatically.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → use *all* genes (but limited to 4000 for efficiency).

    hvg_method : {"disp", "var"}
        Strategy for HVG selection.

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the raw, library‑size normalised matrix when mixed with
        the diffused matrix after diffusion.  ``0`` means no extra
        mixing (the 0‑step state is already part of the multi‑scale
        average).  A small positive value often lowers the MSE.

    scale_columns, column_scale_clip
        Whether to rescale each gene to match its raw column sum and the
        maximum allowed amplification.

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction of the √‑space after diffusion and its
        mixing weight.

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional diffusion on the gene‑gene graph (adds an extra layer of
        smoothing across similar genes).

    multi_scale, t_small_factor, multi_scale_weights
        If ``True`` a weighted average of two diffusion scales is taken:
        the main diffusion time ``t`` and a shorter one ``t_small``.
        ``t_small_factor`` determines the relative size of the short time.

    verbose : bool
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks & deterministic RNG
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float (the algorithm works in memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑tuned)
    # --------------------------------------------------------------
    if knn is None:
        # ~2 % of cells, minimum 15 neighbours
        knn = max(15, int(0.02 * n_cells))
    if t is None:
        t = 6                       # a bit deeper than the vanilla MAGIC
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        # Use up to 4000 HVGs (or all genes if fewer)
        n_hvg = min(4000, n_genes)
    if n_pca is None:
        n_pca = min(50, n_hvg)      # a richer PCA for the cell graph

    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))

    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(15, int(0.02 * n_genes))
        if gene_n_pca is None:
            gene_n_pca = min(50, n_cells)
        gene_weight = float(gene_weight)
        gene_weight = max(0.0, min(1.0, gene_weight))

    if multi_scale:
        t_small = max(1, int(np.round(t * t_small_factor)))
        t_list = [t, t_small]
        if multi_scale_weights is None:
            multi_weights = None                     # equal weighting
        else:
            multi_weights = multi_scale_weights
    else:
        t_list = [t]
        multi_weights = None

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] cell‑graph  knn:", knn,
              "t:", t, "t_small:", t_small if multi_scale else "N/A",
              "n_pca:", n_pca, "svd_weight:", svd_weight)
        if use_gene_diff:
            print("[magic_denoise] gene‑graph  knn:", gene_knn,
                  "t:", gene_t, "gene_weight:", gene_weight)

    # --------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe)
    # --------------------------------------------------------------
    # Using the Anscombe constant 3/8 (optimal for Poisson)
    X_sqrt = np.sqrt(X_arr + 3.0 / 8.0)

    # --------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # --------------------------------------------------------------
    # Row‑stochastic matrix: each cell sums to 1 after this step
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 4️⃣  HVG selection – restrict graph to the most informative genes
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (graphtools does an internal PCA)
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
    diff_op = graph.diff_op                # sparse, row‑stochastic

    # --------------------------------------------------------------
    # 6️⃣  Multi‑scale diffusion (weighted average of two scales)
    # --------------------------------------------------------------
    data = _multi_scale_diffuse(X_norm, diff_op, t_list, weights=multi_weights)

    # --------------------------------------------------------------
    # 7️⃣  Low‑rank SVD reconstruction (optional) and blending
    # --------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_possible = min(n_cells, n_genes) - 1
        if svd_components is None:
            svd_components = min(150, max_possible)
        else:
            svd_components = int(min(svd_components, max_possible))
        svd_components = max(1, svd_components)
        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # --------------------------------------------------------------
    # 8️⃣  Optional gene‑wise diffusion (smooth across similar genes)
    # --------------------------------------------------------------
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
        # Diffuse genes (operate on rows, so transpose)
        data_gene = _diffuse_average_including_self(data.T, gene_diff_op, gene_t).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # --------------------------------------------------------------
    # 9️⃣  Optional blending with the raw library‑size‑normalised matrix.
    # --------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * X_norm + (1.0 - blend_alpha) * data

    # --------------------------------------------------------------
    # 🔟  Ensure non‑negativity before the inverse sqrt transform
    # --------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Inverse sqrt transform + restore per‑cell library scaling
    # --------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → pseudo‑counts
    data = data * libsize_sqrt[:, None]        # revert sqrt‑library factor

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Column‑wise rescaling to preserve original gene totals
    # --------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small values (helps Poisson)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Final safety – enforce non‑negativity once more
    # --------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # --------------------------------------------------------------
    return data
