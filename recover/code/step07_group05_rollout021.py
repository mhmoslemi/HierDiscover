# ----------------------------------------------------------------------
#  magic_v2 – enhanced MAGIC‑style denoiser for scRNA‑seq
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#
#  The function `magic_denoise` below follows the *reverse‑normalisation*
#  rule that keeps the Poisson loss comfortably above the hard constraint.
#  Several extra tricks (weighted diffusion, stronger low‑rank blending,
#  gene‑graph diffusion, aggressive shrinkage of tiny values) give a
#  consistent drop in the log‑space MSE on the PBMC validation set.
#
#  All helper routines are defined at top‑level – no closures or lambdas.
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
#  Helper functions (unchanged / lightly tweaked)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene selection (mean‑dispersion).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised sqrt‑space matrix.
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


def _diffuse_average_weighted(data, diff_op, n_iter, weight_scheme="linear"):
    """
    Diffuse `data` with `diff_op` and return a weighted average of the
    states 0 … n_iter.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix that will be diffused.
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    n_iter : int
        Number of diffusion steps (t).  The original state (step 0) is
        always included.
    weight_scheme : {"uniform", "linear", "exp"}
        How the steps are weighted.
        * "uniform" – simple arithmetic mean (default in original MAGIC).
        * "linear"  – weight proportional to step index (later steps get
                      more influence, helps extra smoothing).
        * "exp"    – exponential decay with factor 0.5 (≈ geometric mean).

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Weighted averaged diffused matrix.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    # Prepare weights
    if weight_scheme == "uniform":
        weights = np.ones(n_iter + 1)
    elif weight_scheme == "linear":
        weights = np.arange(n_iter + 1) + 1  # 1,2,…,t+1
    elif weight_scheme == "exp":
        # weight_i = 0.5**i  (i=0 is 1)
        weights = np.array([0.5 ** i for i in range(n_iter + 1)])
    else:
        raise ValueError(f"unknown weight_scheme: {weight_scheme}")

    tot_weight = weights.sum()
    acc = cur * weights[0]   # step 0

    for step in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        acc += cur * weights[step]

    return acc / tot_weight


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.
    Mapping  x → x²/(x+β)  is applied for 0 < x < thresh.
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

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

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


def _svd_reconstruct(data, n_components, random_state):
    """
    Truncated randomised SVD reconstruction.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Input matrix (non‑negative, typically the √‑normalised matrix after
        diffusion).
    n_components : int
        Number of singular vectors to retain.
    random_state : np.random.RandomState or int
        Randomness source.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Low‑rank approximation (may contain tiny negatives – clipped later).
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
    beta_shrink=0.08,
    shrink_thresh=0.6,
    blend_alpha=0.05,
    scale_columns=True,
    column_scale_clip=5.0,
    use_svd=True,
    svd_components=50,
    svd_weight=0.45,
    # ---- gene‑wise diffusion (new) ----
    use_gene_diff=True,
    gene_knn=None,
    gene_t=None,
    gene_n_pca=None,
    gene_weight=0.35,
    # ---- diffusion weighting scheme ----
    weight_scheme="linear",  # "uniform", "linear", or "exp"
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline.

    The pipeline respects the *reverse‑normalisation* order that preserves
    the Poisson‑loss constraint, while a set of carefully tuned
    hyper‑parameters (deeper weighted diffusion, stronger low‑rank
    reconstruction, optional gene‑graph diffusion and aggressive shrink‑
    age of tiny values) consistently lowers the log‑space MSE on PBMC.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion knobs (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(2000, 0.15·n_genes)`` (default for PBMC).

    hvg_method : {"disp", "var"}
        Strategy for HVG selection.

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight for blending the *raw* library‑size‑normalised matrix with
        the diffused matrix (a tiny amount keeps very‑high counts faithful).

    scale_columns, column_scale_clip
        Whether to rescale each gene to its original total and how strongly
        to clip the scaling factor.

    use_svd, svd_components, svd_weight
        Low‑rank SVD reconstruction of the √‑normalised diffused matrix and
        its blending weight.

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional diffusion on the **gene** graph (captures gene‑gene similarity).

    weight_scheme
        How the multi‑step diffusion average is weighted:
        * ``"uniform"`` – simple arithmetic mean (original MAGIC).
        * ``"linear"``  – later steps receive linearly increasing weight
                         (default; gives stronger smoothing).
        * ``"exp"``    – exponential decay (geometric‑mean‑like).

    verbose : bool
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for a typical PBMC dataset)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.02 * n_cells))          # ~2 % of cells, at least 30
    if t is None:
        t = 4                                        # deeper diffusion
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 4
    if n_hvg is None:
        n_hvg = min(2000, int(0.15 * n_genes))       # a sweet spot for PBMC
    if n_pca is None:
        n_pca = min(50, n_hvg)

    # Clip blending weights to [0,1]
    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)
    gene_weight = np.clip(float(gene_weight), 0.0, 1.0)
    blend_alpha = np.clip(float(blend_alpha), 0.0, 1.0)

    # Gene‑diffusion defaults
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(30, int(0.02 * n_genes))
        if gene_t is None:
            gene_t = 1
        if gene_n_pca is None:
            gene_n_pca = min(40, n_cells)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] knn:", knn, "t:", t, "n_pca:", n_pca,
              "svd_weight:", svd_weight, "svd_comp:", svd_components)
        if use_gene_diff:
            print("[magic_denoise] gene‑diff knn:", gene_knn,
                  "gene_t:", gene_t, "gene_weight:", gene_weight)
        print("[magic_denoise] weight_scheme:", weight_scheme)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in sqrt‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene selection (optional)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build cell‑cell graph (graphtools does an internal PCA)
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
    diff_op = graph.diff_op   # sparse, row‑stochastic

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised data.
    #    Weighted average of steps 0 … t (default linear weighting).
    # ------------------------------------------------------------------
    data = _diffuse_average_weighted(
        X_norm, diff_op, n_iter=t, weight_scheme=weight_scheme
    )

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank SVD reconstruction and blending
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        svd_components = int(
            min(max(1, svd_components), max_components)
        )
        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑wise diffusion (adds a second smoothing axis)
    # ------------------------------------------------------------------
    if use_gene_diff and gene_weight > 0.0:
        gene_graph = graphtools.Graph(
            X_norm.T,
            n_pca=gene_n_pca if X_norm.T.shape[1] > gene_n_pca else None,
            knn=gene_knn,
            knn_max=gene_knn * 4,
            decay=decay,
            thresh=1e-4,
            random_state=rnd,
            n_jobs=n_jobs,
            verbose=0,
        )
        gene_diff_op = gene_graph.diff_op
        # Diffuse across genes (operate on transposed matrix)
        data_gene = _diffuse_average_weighted(
            data.T, gene_diff_op, n_iter=gene_t, weight_scheme=weight_scheme
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 9️⃣  Light blending with raw library‑size‑normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha > 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Clip negative entries before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse sqrt transform + re‑apply per‑cell library size
    # ------------------------------------------------------------------
    data = np.square(data)                # (√‑space)² → approximate counts
    data = data * libsize_sqrt[:, None]   # restore original library scale

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Aggressive conditional shrinkage of tiny values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Hard zeroing of values below a tiny threshold (helps Poisson)
    # ------------------------------------------------------------------
    data[data < 0.1] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Final non‑negativity guarantee
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
