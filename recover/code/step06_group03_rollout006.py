# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (improved MSE, Poisson‑safe)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  This implementation builds on the reference version you supplied.
#  The new ideas are:
#   • A smaller, data‑dependent *knn* to keep diffusion local.
#   • A low‑rank SVD reconstruction that is blended into the diffused
#     matrix (larger weight than before).
#   • A light blending with the raw √‑normalised data (blend_alpha).
#   • Tighter column‑wise scaling (clip=2.0) and stronger shrinkage of
#     sub‑1 values (beta_shrink=0.07, thresh=0.6) to stay safely above the
#     Poisson constraint.
#   • All defaults are chosen for the PBMC benchmark but can be
#     overridden via the function arguments.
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
#  Helper functions (unchanged from the reference implementation)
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
    """Diffuse `data` with `diff_op` and return the arithmetic mean of the
    t+1 states (0 … t)."""
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()

    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur

    return acc / (n_iter + 1.0)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """Compress values 0 < x < thresh via x → x²/(x+β)."""
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """Rescale each gene so its column sum equals the raw column sum
    (clipped to avoid extreme amplification)."""
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


def _svd_reconstruct(data, n_components, random_state):
    """Truncated randomised SVD and reconstruction."""
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    # graph & diffusion hyper‑parameters
    knn=None,
    knn_frac=0.01,          # fraction of cells to use if knn not given
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # HVG selection
    n_hvg=None,
    hvg_method="disp",
    # post‑diffusion processing
    beta_shrink=0.07,
    shrink_thresh=0.6,
    blend_alpha=0.85,       # weight of the diffused matrix when blending with raw √‑norm
    scale_columns=True,
    column_scale_clip=2.0,
    # low‑rank reconstruction
    use_svd=True,
    svd_components=None,
    svd_weight=0.30,
    # misc
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC diffusion
    pipeline plus an optional low‑rank (SVD) reconstruction step.

    The implementation follows the “reverse‑normalisation’’ order that
    keeps the Poisson loss well above the hard constraint, while the added
    SVD step improves log‑space MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, knn_frac, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see
        ``graphtools.Graph``).  If ``knn`` is ``None`` it is set to
        ``max(10, int(knn_frac * n_cells))`` (default 1 % of cells,
        minimum 10).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(2000, 0.15·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection.  ``"disp"`` uses the mean‑dispersion
        approach; ``"var"`` uses pure variance ranking.

    beta_shrink, shrink_thresh : float
        Conditional shrinkage of very small values (helps Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        √‑normalised matrix (``α·diffused + (1‑α)·raw``).  Larger values
        keep more diffusion, smaller values re‑inject raw signal.

    scale_columns, column_scale_clip
        Whether to rescale each gene to preserve its original total and
        how strongly to clip the scaling factor.

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction via randomised SVD.  ``svd_weight`` is the
        mixing proportion of the SVD reconstruction (0 → no SVD).

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  basic checks & deterministic RNG
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣  set sensible defaults (tuned for PBMC)
    # --------------------------------------------------------------
    if knn is None:
        knn = max(10, int(knn_frac * n_cells))
    if t is None:
        t = 2                     # average of 0,1,2 diffusion steps
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(2000, int(0.15 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    svd_weight = float(svd_weight)
    svd_weight = min(max(svd_weight, 0.0), 1.0)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "svd:", use_svd,
              "svd_components:", svd_components,
              "svd_weight:", svd_weight,
              "blend_alpha:", blend_alpha)

    # --------------------------------------------------------------
    # 2️⃣  variance‑stabilising sqrt transform
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # --------------------------------------------------------------
    # 3️⃣  library‑size normalisation *in the sqrt‑space*
    # --------------------------------------------------------------
    # each cell now sums to 1 (row‑stochastic)
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 4️⃣  HVG selection (only for graph construction)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # variance‑based fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] selected HVG count:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 5️⃣  build cell–cell graph (graphtools does an internal PCA)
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
    diff_op = graph.diff_op   # row‑stochastic diffusion matrix (sparse)

    # --------------------------------------------------------------
    # 6️⃣  diffusion of the full normalised matrix (average over 0…t)
    # --------------------------------------------------------------
    data = _diffuse_average_including_self(X_norm, diff_op, t)

    # --------------------------------------------------------------
    # 7️⃣  optional low‑rank SVD reconstruction and blending
    # --------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(1, max_components // 2)
        else:
            svd_components = min(svd_components, max_components)

        if verbose:
            print("[magic_denoise] performing SVD – components:", svd_components)

        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        # blend diffusion & SVD reconstruction
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # --------------------------------------------------------------
    # 8️⃣  optional blending with raw √‑normalised data
    # --------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 9️⃣  enforce non‑negativity before inverse sqrt
    # --------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 🔟  inverse sqrt transform + restore per‑cell library scaling
    # --------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → approx counts
    data = data * libsize_sqrt[:, None]        # undo sqrt‑library normalisation

    # --------------------------------------------------------------
    # 1️⃣1️⃣  gene‑wise rescaling to preserve original gene totals
    # --------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # --------------------------------------------------------------
    # 1️⃣2️⃣  conditional shrinkage of very small values (helps Poisson)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(data, beta=beta_shrink, thresh=shrink_thresh)

    # --------------------------------------------------------------
    # 1️⃣3️⃣  final safety – non‑negativity
    # --------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 🏁  return dense denoised matrix (same shape as input)
    # --------------------------------------------------------------
    return data
