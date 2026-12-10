# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC benchmark – version 3)
#  ------------------------------------------------------------
#  New ideas over version 2:
#    • optional second diffusion depth (bag‑of‑diffusions)
#    • low‑rank PCA reconstruction of the diffused matrix
#    • column‑wise re‑scaling after low‑rank step
#    • slightly stronger shrinkage of sub‑1 values
#  --------------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import PCA

# ----------------------------------------------------------------------
#  Helper functions (all top‑level – no closures)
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

    # raw dispersion: var / (mean + eps)
    disp = gene_vars / (gene_means + eps)

    # bin genes by log10(mean)
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

    # compute Z‑score of dispersion within each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur_disp = disp[mask]
        cur_z = (cur_disp - cur_disp.mean()) / (cur_disp.std() + eps)
        norm_disp[mask] = cur_z

    # return indices of the top‑n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average_including_self(data, diff_op, n_iter: int):
    """
    Diffuse `data` using the diffusion operator `diff_op` and return the
    arithmetic mean of the t+1 states 0 … t (the 0‑step is the original data).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix that will be diffused.
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    n_iter : int
        Number of diffusion steps (t).  The returned matrix is the average
        of the (t+1) states.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Averaged diffused matrix.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()  # include the 0‑step state

    for _ in range(n_iter):
        cur = diff_op.dot(cur)  # one diffusion step
        acc += cur
    return acc / (n_iter + 1.0)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.
    For 0 < x < thresh the mapping  x → x²/(x+β)  is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray (non‑negative)
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 1.0)
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """
    Rescale each gene so that its column sum matches the original raw
    column sum (clipped to avoid extreme amplification).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Matrix to be rescaled.
    raw_counts : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix (non‑negative).
    clip : float, optional (default = 5.0)
        Maximal absolute multiplicative factor.
    eps : float, optional (default = 1e‑12)
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


def _low_rank_approximation(data, n_components, random_state=None):
    """
    Low‑rank reconstruction of `data` using randomized PCA.
    The function keeps only the top `n_components` principal components
    (if feasible) and reconstructs the matrix.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Matrix to be approximated (dense, non‑negative).
    n_components : int
        Number of components to retain.  If `n_components` is None,
        ≤0 or ≥ min(data.shape) the original matrix is returned unchanged.
    random_state : int, RandomState or None, optional
        Random seed for the PCA ``svd_solver='randomized'`` path.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Low‑rank approximation of ``data``.
    """
    if (
        n_components is None
        or n_components <= 0
        or n_components >= min(data.shape)
    ):
        return data

    pca = PCA(
        n_components=n_components,
        svd_solver="randomized",
        random_state=random_state,
        iterated_power=2,
    )
    # Fit & transform
    transformed = pca.fit_transform(data)
    # Reconstruct in the original space
    recon = pca.inverse_transform(transformed)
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
    beta_shrink=0.05,
    shrink_thresh=0.8,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=5.0,
    n_svd=30,
    svd_random_state=None,
    extra_t_factor=1.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline.

    The algorithm extends the previous version with
        – an optional second diffusion depth (bag‑of‑diffusions),
        – a low‑rank PCA reconstruction of the diffused matrix,
        – a second column‑wise rescaling after the low‑rank step,
        – a slightly stronger conditional shrinkage of sub‑1 values.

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
        Strategy for HVG selection. ``"disp"`` uses the mean‑dispersion
        approach; ``"var"`` falls back to pure variance ranking.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix
        (``α·diffused + (1‑α)·raw``).  Default ``0.0`` means no extra
        blending – the identity is already part of the diffusion average.

    scale_columns : bool, default True
        If True, each gene is rescaled to reproduce its original raw total.
        The factor is clipped by ``column_scale_clip`` to keep the operation
        numerically stable.

    column_scale_clip : float, default 5.0
        Maximal absolute multiplicative factor applied during column scaling.

    n_svd : int or None
        Number of principal components kept for the low‑rank reconstruction.
        ``None`` disables this step.  Typical values 20‑40 work well for PBMC.

    svd_random_state : int, RandomState or None
        Random seed for the stochastic PCA step.

    extra_t_factor : float ≥ 1.0
        If > 1.0 a second diffusion depth ``round(t * extra_t_factor)`` is
        computed and averaged together with the primary diffusion.  Set to
        ``1.0`` to disable.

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

    # Work with a dense float copy (scprep works on both dense & sparse)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(5, int(0.01 * n_cells))          # ~1 % of cells
    if t is None:
        t = 2                                        # primary diffusion depth
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    # ------------------------------------------------------------------
    # 2️⃣  Square‑root variance‑stabilising transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)      # add 0.5 to avoid sqrt(0) bias

    # ------------------------------------------------------------------
    # 3️⃣  Row‑normalisation *in* sqrt‑space (each cell sums to 1)
    # ------------------------------------------------------------------
    # scprep.normalize.library_size_normalize returns the normalised matrix
    # and, with ``return_library_size=True``, the per‑cell sum (the “library
    # size” in the sqrt domain).  The keyword ``rescale`` is equivalent to the
    # typical ``target_sum=1`` and matches the original reference code.
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene selection for graph construction
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # variance‑only ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise]  HVG selection →", hvgs.size, "genes")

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
    diff_op = graph.diff_op  # row‑stochastic diffusion matrix (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised data.
    #    Average both the primary diffusion depth ``t`` and, optionally,
    #    a second depth ``t2 = round(t * extra_t_factor)``.
    # ------------------------------------------------------------------
    t_vals = [int(t)]
    if extra_t_factor > 1.0:
        t2 = int(round(t * extra_t_factor))
        if t2 != t_vals[0] and t2 > 0:
            t_vals.append(t2)

    if verbose:
        print("[magic_denoise]  Diffusion depths →", t_vals)

    diffused_sum = np.zeros_like(X_norm, dtype=np.float64)
    for depth in t_vals:
        diffused_sum += _diffuse_average_including_self(X_norm, diff_op, depth)
    data = diffused_sum / float(len(t_vals))

    # ------------------------------------------------------------------
    # 7️⃣  Optional blending with the raw normalised matrix (α‑blend)
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Low‑rank reconstruction in the sqrt‑space (optional)
    # ------------------------------------------------------------------
    if n_svd is not None and n_svd > 0:
        data = _low_rank_approximation(
            data, n_components=n_svd, random_state=svd_random_state or random_state
        )
        # Minor negative excursions can appear after PCA; clip to 0.
        np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 9️⃣  Inverse sqrt transform & restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                 # (√‑space)² → ≈ counts
    data = data * libsize_sqrt[:, None]    # restore original magnitude

    # ------------------------------------------------------------------
    # 🔟  Optional gene‑wise rescaling to preserve original column totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Return dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
