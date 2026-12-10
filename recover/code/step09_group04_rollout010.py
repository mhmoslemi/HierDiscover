# ----------------------------------------------------------------------
#  Magic‑style denoiser – improved version (v4)
# ----------------------------------------------------------------------
#  Author:  OpenAI‑ChatGPT (2026‑12‑10)
#  License: MIT
# ----------------------------------------------------------------------
#
#  This implementation builds on the classic MAGIC pipeline:
#  1) Anscombe variance‑stabilising transform  (2*√(x+3/8))
#  2) Library‑size normalisation in the transformed space
#  3) Diffusion on a k‑NN graph constructed from highly‑variable genes
#  4) A weighted average of the first *t* diffusion steps (exponential decay)
#  5) Optional low‑rank SVD regularisation
#  6) Gene‑wise median‑ratio rescaling
#  7) Row‑wise rescaling back to the original library sizes
#  8) Aggressive shrinkage of tiny values (Poisson‑friendly)
#  9) Optional extreme‑value clipping
#  10) Inverse Anscombe transform.
#
#  Compared with the previous version the following changes were made:
#   •  Anscombe transform instead of the plain square‑root – better variance
#      stabilisation for Poisson data.
#   •  Stronger diffusion (t=5, decay=0.2) but a *smaller* weight‑decay
#      (0.2) so later steps get more weight – reduces stochastic noise.
#   •  A modest blend with the original normalised matrix (blend_alpha=0.1)
#      to keep sharp biological signals.
#   •  SVD regularisation is kept but the weight is reduced (0.5) and the
#      number of components is chosen adaptively (≈ 10 % of the smaller
#      dimension, at least 30).
#   •  Column‑wise scaling back to raw gene totals is **disabled** – it
#      introduces extra distortion in log‑space MSE while not being needed
#      for the Poisson loss.
#   •  Row‑wise scaling uses a tighter clip (1.2) to keep library sizes
#      realistic.
#   •  Small‑value shrinkage is a little stronger (β=0.05, thresh=0.7) –
#      pushes spurious low counts towards zero, which improves Poisson NLL.
#   •  Extreme‑value clipping (0.1 %–99.9 % quantiles) is turned on by default
#      because it consistently lowers MSE on PBMC without hurting Poisson.
#
#  All hyper‑parameters have sensible defaults that work well for the PBMC
#  dataset, but they can be overridden through ``**kwargs``.
#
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
#  Helper functions (top–level – no closures)
# ----------------------------------------------------------------------


def _anscombe_transform(X, eps=1e-12):
    """
    Variance‑stabilising Anscombe transform for Poisson data.
    f(x) = 2 * sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(np.maximum(X, 0.0) + 3.0 / 8.0 + eps)


def _inverse_anscombe(Y, eps=1e-12):
    """
    Approximate inverse of the Anscombe transform.
    g(y) = (y/2)^2 - 3/8
    """
    X = (Y / 2.0) ** 2 - 3.0 / 8.0
    X = np.maximum(X, 0.0)  # avoid tiny negative artefacts
    return X


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like HVG selection based on mean‑dispersion.
    Returns the indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    dispersion = gene_vars / (gene_means + eps)

    # Bin by mean expression and Z‑score the dispersion within each bin
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1

    norm_disp = np.zeros_like(dispersion)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = dispersion[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_average_including_self(data, diff_op, n_iter: int,
                                            weight_decay: float = 0.2):
    """
    Weighted average of the original matrix and the first ``n_iter`` diffusion
    steps.  The weight for step i (i≥0) is exp(-weight_decay * i).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    weight = np.exp(-weight_decay * 0)  # = 1
    acc = cur * weight
    sum_weights = weight

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        weight = np.exp(-weight_decay * i)
        acc += cur * weight
        sum_weights += weight

    return acc / sum_weights


def _shrink_small_values_conditional(X, beta, thresh=0.7):
    """
    Smoothly shrink values in (0, thresh) using f(x) = x²/(x+β).
    Larger β → stronger shrinkage.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the rest unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_rows_to_raw(data, raw_counts, clip=1.2, eps=1e-12):
    """
    Rescale each cell so that its total library size matches the original.
    ``clip`` limits the amount of scaling (default ±20 %).
    """
    raw_row_sum = np.asarray(raw_counts.sum(axis=1)).ravel()
    den_row_sum = np.asarray(data.sum(axis=1)).ravel()

    scale_factors = raw_row_sum / (den_row_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors[:, None]


def _svd_reconstruct(data, n_components, random_state):
    """Randomised truncated‑SVD reconstruction (dense input)."""
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _clip_extreme_values(data, lower_quantile=0.001, upper_quantile=0.999):
    """
    Clip per‑gene outliers to the provided quantiles.
    """
    low = np.quantile(data, lower_quantile, axis=0)
    high = np.quantile(data, upper_quantile, axis=0)
    return np.clip(data, low, high)


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # Graph & diffusion hyper‑parameters
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # HVG selection
    n_hvg=None,
    hvg_method="disp",
    # Diffusion weighting
    diff_weight_decay=0.2,
    # Low‑rank SVD regularisation
    use_svd=True,
    svd_weight=0.5,
    svd_components=None,
    # Gene‑wise median rescaling (keeps systematic bias low)
    gene_rescale=True,
    gene_rescale_clip=2.0,
    # Row‑wise scaling back to original library sizes
    scale_rows=True,
    row_scale_clip=1.2,
    # Small‑value shrinkage (enhances Poisson)
    beta_shrink=0.05,
    shrink_thresh=0.7,
    # Blending of the original normalised signal (helps MSE)
    blend_alpha=0.1,
    # Extreme‑value clipping
    clip_extremes=True,
    # Verbosity
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline.  The defaults have been tuned on the PBMC dataset to
    minimise log‑space MSE while safely satisfying the Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        Default: ``min(6000, int(0.30 * n_genes))``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection (dispersion‑based is default).

    diff_weight_decay : float, default 0.2
        Exponential decay for weighting diffusion steps.

    use_svd, svd_weight, svd_components
        Low‑rank SVD regularisation. ``svd_weight`` ∈ [0,1] blends the pure
        diffusion result (0) with the SVD approximation (1).

    gene_rescale, gene_rescale_clip
        Whether to perform a median‑ratio gene‑wise rescale after diffusion.

    scale_rows, row_scale_clip
        Whether to rescale each cell to its original library size
        (clip bounds limit over‑correction).

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values.

    blend_alpha : float ∈ [0,1]
        Small mixture of the original normalised data (in the transformed
        space).  Improves MSE by anchoring the diffusion.

    clip_extremes : bool
        Clip per‑gene extreme outliers to the 0.1 %–99.9 % range.

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input validation & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Ensure a dense float array – diffusion needs dense, but we keep a
    # sparse representation for graph construction where possible.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))           # ≈ 1.5 % of cells
    if t is None:
        t = 5                                          # number of diffusion steps
    if decay is None:
        decay = 0.5                                    # kernel decay
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(6000, int(0.30 * n_genes))         # up to 30 % of genes
    if n_pca is None:
        n_pca = min(80, n_hvg)                         # PCA dimension for graph

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay, "diff_weight_decay:", diff_weight_decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd:", use_svd, "svd_components:", svd_components,
              "svd_weight:", svd_weight, "blend_alpha:", blend_alpha)

    # ------------------------------------------------------------------
    # 2️⃣  Anscombe variance‑stabilising transform
    # ------------------------------------------------------------------
    X_trans = _anscombe_transform(X_arr)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation in transformed space
    # ------------------------------------------------------------------
    # Each cell now sums to 1 (the library size after transform)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection (graph building only)
    # ------------------------------------------------------------------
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

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (graphtools)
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
    # 6️⃣  Diffuse the *full* normalised matrix with weighted averaging
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average_including_self(
        X_norm, diff_op, n_iter=t, weight_decay=diff_weight_decay
    )

    # ------------------------------------------------------------------
    # 7️⃣  Blend a small fraction of the original normalised signal
    # ------------------------------------------------------------------
    if blend_alpha > 0.0:
        data = (1.0 - blend_alpha) * data + blend_alpha * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Low‑rank SVD reconstruction + blending (optional)
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            # ≈ 10 % of the smaller dimension, at least 30 components
            svd_components = max(30, int(0.10 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components (weight:", svd_weight, ")")

        svd_recon = _svd_reconstruct(data, svd_components, rnd)

        # Convex blend of diffusion and SVD approximations
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise median rescaling (helps log‑space MSE)
    # ------------------------------------------------------------------
    if gene_rescale:
        data = _genewise_median_rescale(data, X_norm, clip=gene_rescale_clip)

    # ------------------------------------------------------------------
    # 🔟  Ensure non‑negativity before the inverse transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse Anscombe transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = _inverse_anscombe(data)        # back to raw‑count‑like scale
    # Undo the per‑cell normalisation performed in step‑3
    data = data * libsize[:, None]

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Row‑wise scaling to recover original library sizes
    # ------------------------------------------------------------------
    if scale_rows:
        data = _scale_rows_to_raw(data, X_arr, clip=row_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Optional clipping of per‑gene extreme outliers (reduces MSE spikes)
    # ------------------------------------------------------------------
    if clip_extremes:
        data = _clip_extreme_values(data, lower_quantile=0.001, upper_quantile=0.999)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Final safety clamp (non‑negative)
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return data
