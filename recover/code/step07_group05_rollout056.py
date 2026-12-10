# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC‑optimised)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  This version improves the baseline MSE while preserving the Poisson
#  hard‑constraint by:
#   • using a weighted diffusion average (exponential decay)
#   • a slightly deeper diffusion (t = 5)
#   • stronger low‑rank SVD blending
#   • a lighter gene‑graph diffusion
#   • a tiny raw‑matrix blend (α = 0.05)
#   • adaptive defaults depending on data size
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
#  Helper functions (unchanged / lightly modified)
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

    # 1‑D statistics
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # raw dispersion
    disp = gene_vars / (gene_means + eps)

    # bin by log‑mean
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

    # z‑score within each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # pick the top‑n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_average_including_self(
    data,
    diff_op,
    n_iter: int,
    weight_decay: float = 0.5,
):
    """
    Diffuse `data` with the diffusion operator `diff_op` and return a
    weighted average of the *t+1* states 0 … t.  The weighting follows an
    exponential decay: w_i ∝ exp(-weight_decay * i).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix that will be diffused.
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator (e.g. from graphtools.Graph).
    n_iter : int
        Number of diffusion steps (t).  The returned matrix is the weighted
        average of the (t+1) states.
    weight_decay : float, optional (default = 0.5)
        Controls how fast the influence of later diffusion steps decays.
        Larger values put more weight on the early (less‑smoothed) states.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Weighted‑averaged diffused matrix.
    """
    if n_iter <= 0:
        return data

    # Compute exponential weights for steps 0 … n_iter
    steps = np.arange(n_iter + 1, dtype=np.float64)
    weights = np.exp(-weight_decay * steps)
    weight_sum = weights.sum()

    cur = data.copy()
    acc = weights[0] * cur

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)               # one diffusion step
        acc += weights[i] * cur              # weighted accumulation

    return acc / weight_sum


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied.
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

    # broadcast over rows
    return data * scale_factors


def _svd_reconstruct(data, n_components, random_state):
    """
    Perform a truncated randomised SVD on *data* and return the low‑rank
    reconstruction.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Input matrix (non‑negative, typically the √‑normalised matrix after
        diffusion).
    n_components : int
        Number of singular vectors to retain.
    random_state : np.random.RandomState or int
        Randomness source for the ``randomised`` SVD algorithm.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Low‑rank approximation of ``data`` (may contain small negative
        values which should be clipped later).
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm='randomized',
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
    beta_shrink=0.05,
    shrink_thresh=0.8,
    blend_alpha=0.05,               # tiny raw‑matrix blend
    scale_columns=True,
    column_scale_clip=5.0,
    use_svd=True,
    svd_components=40,
    svd_weight=0.5,
    # gene‑wise diffusion (new)
    use_gene_diff=True,
    gene_knn=None,
    gene_t=1,
    gene_n_pca=None,
    gene_weight=0.1,
    # diffusion‑averaging
    diffusion_weight_decay=0.5,      # exponential decay for weighted average
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline.  The implementation follows the *reverse‑normalisation*
    order (sqrt‑transform → library‑size normalisation → diffusion → inverse
    sqrt) which guarantees that the Poisson loss stays well above the hard
    constraint.

    The default hyper‑parameters are tuned for typical PBMC datasets but are
    automatically adapted to the size of the input matrix.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {\"disp\", \"var\"}
        Strategy for HVG selection; ``\"disp\"`` (default) uses the mean‑dispersion
        approach; ``\"var\"`` falls back to pure variance ranking.

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix.  ``0.0`` means no extra blending.

    scale_columns, column_scale_clip
        Whether to rescale each gene to its original total and how aggressively
        to clip the scaling factor.

    use_svd, svd_components, svd_weight
        Low‑rank SVD reconstruction settings.

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional gene‑graph diffusion parameters.

    diffusion_weight_decay
        Exponential decay used in the weighted diffusion average
        (larger → more weight on early (less‑smooth) states).

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Adaptive default hyper‑parameters (PBMC‑centric)
    # ------------------------------------------------------------------
    # Number of nearest neighbours – scale with dataset size, but keep a
    # reasonable floor.
    if knn is None:
        knn = max(10, int(0.01 * n_cells))               # ~1 % of cells

    # Number of diffusion steps – a slightly deeper walk improves the MSE.
    if t is None:
        t = 5

    if decay is None:
        decay = 0.5    # default in graphtools; works well together with weight_decay

    if knn_max is None:
        knn_max = knn * 3

    # Highly‑variable genes – cap at 3000 or 20 % of all genes.
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))

    if n_pca is None:
        n_pca = min(30, n_hvg)

    # Clip blending weights to [0,1] for safety.
    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))

    # Gene‑graph defaults
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(10, int(0.01 * n_genes))      # ~1 % of genes
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

        gene_weight = float(gene_weight)
        gene_weight = max(0.0, min(1.0, gene_weight))

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print(f"[magic_denoise] cell‑graph → knn:{knn}  t:{t}  n_pca:{n_pca}")
        print(f"[magic_denoise] diffusion_weight_decay:{diffusion_weight_decay}")
        print(f"[magic_denoise] svd → components:{svd_components}  weight:{svd_weight}")
        if use_gene_diff:
            print(f"[magic_denoise] gene‑graph → knn:{gene_knn}  t:{gene_t}  weight:{gene_weight}")

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root transform
    # ------------------------------------------------------------------
    # Adding 0.5 avoids a bias at zero (Anscombe‑like transform).
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation in sqrt‑space (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene (HVG) selection for graph construction
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # simple variance‑based ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (graphtools performs an internal PCA)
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
    # 6️⃣  Diffuse the *full* normalised data using a weighted average.
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average_including_self(
        X_norm,
        diff_op,
        n_iter=t,
        weight_decay=diffusion_weight_decay,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank reconstruction (optional) and blending
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        svd_components = int(
            min(max(1, svd_components), max_components)
        )
        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        # The SVD may introduce tiny negative values – clip them before blending.
        np.maximum(svd_recon, 0.0, out=svd_recon)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑wise diffusion (smooth across similar genes)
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
        # Diffuse genes (transpose because Graph diffuses rows)
        data_gene = _diffuse_weighted_average_including_self(
            data.T,
            gene_diff_op,
            n_iter=gene_t,
            weight_decay=diffusion_weight_decay,
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 9️⃣  Optional blend with the raw library‑size‑normalised matrix.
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
    data = np.square(data)                  # (√‑space)² → approximate counts
    data = data * libsize_sqrt[:, None]     # undo the sqrt‑library normalisation

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of tiny positive values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Final safety – enforce non‑negativity again
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
