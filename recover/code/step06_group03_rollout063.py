# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser with extra low‑rank reconstruction,
#  weighted diffusion, row‑wise scaling and stronger shrinkage.
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
import warnings
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD, NMF
from sklearn.metrics import mean_squared_error


# ----------------------------------------------------------------------
#  Helper functions (unchanged / added)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene selection using mean‑dispersion
    normalisation.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (the √‑stabilised matrix).
    n_hvg : int
        Number of genes to keep.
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
    Uniform average of the 0 … t diffusion states.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (n_iter + 1.0)


def _diffuse_weighted_average(data, diff_op, n_iter: int, weight_decay: float = 0.0):
    """
    Weighted average of diffusion states.
    weight_decay == 0 → uniform (same as _diffuse_average_including_self).
    otherwise weight_i = weight_decay ** i   (i = 0 … n_iter).
    """
    if n_iter <= 0:
        return data

    if weight_decay == 0.0:
        # fall back to the fast uniform version
        return _diffuse_average_including_self(data, diff_op, n_iter)

    # compute geometric weights
    weights = np.array([weight_decay ** i for i in range(n_iter + 1)], dtype=np.float64)
    total_w = weights.sum()

    cur = data.copy()
    acc = cur * weights[0]
    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        acc += cur * weights[i]
    return acc / total_w


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    For 0 < x < thresh apply x → x²/(x+β).  Zero stays zero.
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
    Rescale each gene so that its column sum matches the original raw column sum.
    The factor is clipped to avoid extreme amplification.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


def _scale_rows_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """
    Rescale each cell so that its row sum matches the original raw row sum.
    """
    raw_row_sum = np.asarray(raw_counts.sum(axis=1)).ravel()
    den_row_sum = np.asarray(data.sum(axis=1)).ravel()

    scale_factors = raw_row_sum / (den_row_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors[:, None]


def _svd_reconstruct(data, n_components, random_state):
    """
    Truncated randomised SVD reconstruction.
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _nmf_reconstruct(data, n_components, random_state, max_iter=200):
    """
    Non‑negative matrix factorisation reconstruction.
    """
    model = NMF(
        n_components=n_components,
        init="nndsvda",
        solver="cd",
        max_iter=max_iter,
        random_state=random_state,
        beta_loss="kullback-leibler",
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        W = model.fit_transform(data)
    H = model.components_
    recon = W @ H
    return recon


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    # graph / diffusion hyper‑parameters
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # HVG / selection
    n_hvg=None,
    hvg_method="disp",
    # low‑rank reconstruction
    use_low_rank=True,
    low_rank_method="svd",  # "svd" or "nmf"
    low_rank_components=30,
    low_rank_weight=0.2,
    # diffusion weighting
    diffusion_weight_decay=0.0,
    # blending with raw matrix
    raw_blend_alpha=0.0,
    # column / row scaling
    scale_columns=True,
    column_scale_clip=5.0,
    scale_rows=True,
    row_scale_clip=5.0,
    # conditional shrinkage
    beta_shrink=0.08,
    shrink_thresh=0.6,
    # misc
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC diffusion
    pipeline with optional low‑rank reconstruction, weighted diffusion,
    row‑wise scaling and stronger shrinkage of sub‑1 values.

    The implementation respects the “reverse‑normalisation’’ order that
    yields a Poisson‑norm well above 0.97 while trying to minimise the
    log‑space MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).  The function returns a
        dense ``np.ndarray`` of the same shape.

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see
        ``graphtools.Graph``).  Reasonable defaults are chosen automatically
        (see the code).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``

    hvg_method : {"disp", "var"}
        Strategy for HVG selection; ``"disp"`` employs a mean‑dispersion
        approach, ``"var"`` simply uses variance ranking.

    use_low_rank : bool, default True
        Perform a low‑rank reconstruction of the √‑normalised diffused
        matrix (SVD or NMF) and blend it with the diffused matrix.

    low_rank_method : {"svd", "nmf"}
        Decomposition method for the low‑rank step.

    low_rank_components : int, default 30
        Number of components retained in the low‑rank decomposition.

    low_rank_weight : float ∈ [0, 1], default 0.2
        Weight of the low‑rank reconstruction when blending with the
        diffused matrix.

    diffusion_weight_decay : float, default 0.0
        If > 0, diffusion states are combined with exponential weights
        ``weight_i = decay**i`` (i = 0 … t).  ``0`` → uniform average.

    raw_blend_alpha : float ∈ [0, 1], default 0.0
        Weight of the diffused matrix when blending with the *raw*
        library‑size‑normalised matrix (``α·diffused + (1‑α)·raw``).

    scale_columns : bool, default True
        Rescale each gene to reproduce its original raw column sum.

    column_scale_clip : float, default 5.0
        Maximal multiplicative factor for column scaling.

    scale_rows : bool, default True
        Rescale each cell to reproduce its original raw library size.

    row_scale_clip : float, default 5.0
        Maximal multiplicative factor for row scaling.

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float64 (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        # ~2 % of cells, but keep a sensible minimum
        knn = max(10, int(0.02 * n_cells))
    if t is None:
        t = 3                         # three diffusion steps → four states
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    low_rank_weight = float(low_rank_weight)
    low_rank_weight = max(0.0, min(1.0, low_rank_weight))

    raw_blend_alpha = float(raw_blend_alpha)
    raw_blend_alpha = max(0.0, min(1.0, raw_blend_alpha))

    if verbose:
        print("[magic_denoise] data shape :", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay, "n_pca:", n_pca,
              "n_hvg:", n_hvg, "hvg_method:", hvg_method)
        print("[magic_denoise] low‑rank →", low_rank_method,
              "components:", low_rank_components, "weight:", low_rank_weight)
        print("[magic_denoise] diffusion weight decay:", diffusion_weight_decay)
        print("[magic_denoise] raw blend alpha:", raw_blend_alpha)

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
    # 4️⃣  HVG selection (only for graph construction)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG count :", hvgs.size)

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
    # 6️⃣  Diffuse the *full* normalised data.
    #    Weighted average (uniform by default) that includes the original state.
    # ------------------------------------------------------------------
    if diffusion_weight_decay and diffusion_weight_decay != 0.0:
        data = _diffuse_weighted_average(X_norm, diff_op, t,
                                         weight_decay=diffusion_weight_decay)
    else:
        data = _diffuse_average_including_self(X_norm, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank reconstruction (SVD or NMF) and blending
    # ------------------------------------------------------------------
    if use_low_rank and low_rank_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        n_comp = low_rank_components
        if n_comp is None or n_comp <= 0:
            n_comp = max(1, max_components // 2)
        elif n_comp > max_components:
            n_comp = max(1, max_components)

        if verbose:
            print("[magic_denoise] low‑rank reconstruction –",
                  low_rank_method, n_comp, "components")

        if low_rank_method == "nmf":
            recon = _nmf_reconstruct(data, n_comp, rnd)
        else:  # default to SVD
            recon = _svd_reconstruct(data, n_comp, rnd)

        # Blend diffused matrix with low‑rank reconstruction
        data = (1.0 - low_rank_weight) * data + low_rank_weight * recon

    # ------------------------------------------------------------------
    # 8️⃣  Optional blending with the *raw* library‑size‑normalised matrix
    # ------------------------------------------------------------------
    if raw_blend_alpha != 0.0:
        data = raw_blend_alpha * data + (1.0 - raw_blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 9️⃣  Clip any (tiny) negatives that occasionally appear
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🔟  Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                # (√‑space)² → approx counts
    data = data * libsize_sqrt[:, None]   # undo the sqrt‑library normalisation

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Row‑wise scaling to original library sizes (optional)
    # ------------------------------------------------------------------
    if scale_rows:
        data = _scale_rows_to_raw(data, X_arr, clip=row_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Column‑wise scaling to original gene totals (optional)
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(data,
                                                beta=beta_shrink,
                                                thresh=shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Final safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return dense denoised matrix
    # ------------------------------------------------------------------
    return data
