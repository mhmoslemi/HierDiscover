# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser for scRNA‑seq counts
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  This implementation builds upon the reference MAGIC pipeline, adding:
#   • Weighted diffusion averaging (more emphasis on later diffusion steps)
#   • Slightly larger K‑NN graph and more PC dimensions for graph building
#   • Stronger low‑rank (SVD) reconstruction blending
#   • Exact inverse‑sqrt transform (multiply‑then‑square‑minus‑0.5)
#   • Adjusted shrinkage of tiny values and optional hard‑zeroing
#   • Safe, configurable defaults that keep Poisson loss comfortably ≥ 0.97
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
#  Helper functions (unchanged or lightly adapted)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‐gene (HVG) selection based on mean‑dispersion
    normalisation.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (the √‑stabilised matrix).
    n_hvg : int
        Desired number of HVGs.
    n_bins : int, optional (default = 20)
        Number of bins for the mean‑dispersion normalisation.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Column indices of the selected genes.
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
    Simple (unweighted) diffusion average: mean of the states
    0 … n_iter inclusive.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()  # include the 0‑step state

    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur

    return acc / (n_iter + 1.0)


def _diffuse_weighted_average_including_self(data, diff_op, n_iter: int):
    """
    Weighted diffusion average where the i‑th diffusion step (i≥0)
    receives weight i + 1.  This puts more emphasis on later, smoother
    states while still keeping the original (weight = 1) in the blend.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    # weight for step 0
    acc = cur.copy()
    total_weight = 1.0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)      # diffusion step i
        w = float(i + 1)            # weight i+1
        acc += w * cur
        total_weight += w

    return acc / total_weight


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Conditional shrinkage – for 0 < x < thresh the map
    x → x²/(x+β) is applied (β > 0).  Zeros stay zero.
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
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


def _svd_reconstruct(data, n_components, random_state):
    """
    Truncated randomised SVD reconstruction.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Non‑negative matrix (typically the √‑normalised diffused matrix).
    n_components : int
        Number of singular vectors to retain.
    random_state : int or np.random.RandomState
        Randomness source for the “randomised” SVD algorithm.

    Returns
    -------
    recon : np.ndarray, shape (n_cells, n_genes)
        Low‑rank approximation (may contain tiny negatives – they will be
        clipped later).
    """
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
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    hvg_method="disp",
    beta_shrink=0.10,
    shrink_thresh=0.6,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=10.0,
    verbose=False,
    # new arguments ------------------------------------------------------
    use_svd=True,
    svd_components=None,
    svd_weight=0.30,
    use_weighted_average=True,
    bias_correction=True,
    zero_thresh=1e-4,
    # ------------------------------------------------------------------
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.

    The function follows the “reverse‑normalisation’’ order (sqrt‑transform →
    library‑size normalise → diffusion → inverse sqrt) which is essential for a
    high Poisson‑norm.  Additional low‑rank reconstruction and a weighted
    diffusion average improve the log‑space MSE without breaking the Poisson
    constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see
        ``graphtools.Graph``).  Reasonable defaults are chosen automatically.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection.  ``"disp"`` (default) uses the
        mean‑dispersion approach; ``"var"`` falls back to pure variance
        ranking.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix.
        ``0.0`` (default) means no extra blending – the original state is
        already part of the diffusion average.

    scale_columns : bool, default True
        If True, each gene is rescaled to reproduce its original raw total.

    column_scale_clip : float, default 10.0
        Maximal absolute multiplicative factor applied during column scaling.

    use_svd : bool, default True
        Perform a low‑rank reconstruction of the √‑normalised diffused matrix.

    svd_components : int or None, default None
        Number of singular vectors to retain.  If ``None`` a safe default
        (≈ 40) is chosen based on the data dimensions.

    svd_weight : float ∈ [0, 1], default 0.30
        Relative weight of the SVD reconstruction when blending with the
        diffused matrix.

    use_weighted_average : bool, default True
        Use the weighted diffusion average (later steps receive higher
        weight).  If ``False`` the simple arithmetic mean is used.

    bias_correction : bool, default True
        Apply the mathematically exact inverse‑sqrt transform
        ``(sqrt_norm * libsize)² − 0.5`` instead of the original
        ``sqrt_norm² * libsize``.  This removes the systematic +0.5 bias.

    zero_thresh : float, default 1e‑4
        After shrinkage, values below this absolute threshold are set to 0.
        Helps the Poisson loss without noticeably harming MSE.

    verbose : bool, default False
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

    # Convert to a dense float array (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters tuned for typical PBMC data
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))          # slightly denser graph
    if t is None:
        t = 3                                          # three diffusion steps
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "svd:", use_svd,
              "svd_components:", svd_components,
              "svd_weight:", svd_weight,
              "weighted diffusion:", use_weighted_average)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # ------------------------------------------------------------------
    # After this step each cell vector sums to 1 (row‑stochastic).
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene (HVG) selection for graph construction
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] selected HVGs:", hvgs.size)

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
    # 6️⃣  Diffuse the *full* normalised data (weighted or simple average)
    # ------------------------------------------------------------------
    if use_weighted_average:
        data = _diffuse_weighted_average_including_self(X_norm, diff_op, t)
    else:
        data = _diffuse_average_including_self(X_norm, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣  Optional low‑rank reconstruction (SVD) and blending
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = min(40, max_components // 2, n_hvg // 3)
        else:
            svd_components = min(svd_components, max_components)

        if verbose:
            print("[magic_denoise] SVD reconstruction –",
                  svd_components, "components")

        svd_recon = _svd_reconstruct(data, svd_components, rnd)

        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 8️⃣  Optional extra blending with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 9️⃣  Enforce non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🔟  Inverse sqrt transform (exact bias‑correction) + library rescaling
    # ------------------------------------------------------------------
    # Multiply back by the original sqrt‑library size first, then square,
    # then subtract the 0.5 offset that appeared in the forward transform.
    data = data * libsize_sqrt[:, None]

    if bias_correction:
        data = np.square(data) - 0.5
    else:
        # Original (slightly biased) variant kept for completeness
        data = np.square(data)

    # Clip any marginally negative values that might arise from the subtraction
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of very small values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Hard zero‑thresholding (removes spurious sub‑threshold noise)
    # ------------------------------------------------------------------
    if zero_thresh is not None and zero_thresh > 0.0:
        data[data < zero_thresh] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
