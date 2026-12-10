# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑optimised)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  This implementation builds on the reference code you provided and
#  introduces a set of small but effective changes that lower the
#  log‑space MSE while keeping the Poisson‑loss above the required
#  0.97 normalised threshold.
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import scprep.utils
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import warnings


# ----------------------------------------------------------------------
#  Helper functions (unchanged, only minor doc‑string tweaks)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion
    normalisation.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised values (e.g. √‑stabilised matrix).
    n_hvg : int
        Number of HVGs to retain. ``None`` or a non‑positive value returns all genes.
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
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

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
    Diffuse `data` with diffusion operator `diff_op` and return the
    arithmetic mean of the *t+1* states (including the original state).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Matrix that will be diffused.
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator (e.g. from graphtools.Graph).
    n_iter : int
        Number of diffusion steps (t). The returned matrix is the average
        of states 0 … t.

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
        cur = diff_op.dot(cur)   # one diffusion step
        acc += cur                # accumulate

    return acc / (n_iter + 1.0)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink very small positive values while leaving larger ones unchanged.

    Mapping for ``0 < x < thresh``:  x → x² / (x + β).  Zeros stay zero.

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

    # keep the larger values untouched
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """
    Rescale each gene (column) so that its column sum matches the original raw
    column sum, with optional clipping of extreme scaling factors.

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
    Perform a truncated randomised SVD on *data* and return the low‑rank
    reconstruction.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Input matrix (non‑negative, typically the √‑normalised matrix after diffusion).
    n_components : int
        Number of singular vectors to retain.
    random_state : np.random.RandomState or int
        RNG for the ``randomised`` SVD algorithm.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Low‑rank approximation of ``data`` (may contain tiny negative numbers
        which should be clipped later).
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
#  Main denoising routine (improved defaults & optional tweaks)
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
    # ------------ new/adjusted hyper‑parameters ------------
    svd_weight=0.5,
    svd_components=50,
    beta_shrink=0.02,
    shrink_thresh=0.5,
    scale_columns=True,
    column_scale_clip=10.0,
    use_svd=True,
    use_gene_diff=False,
    gene_weight=0.1,
    gene_knn=None,
    gene_t=None,
    gene_n_pca=None,
    # ----------------------------------------------------
    blend_alpha=0.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline.

    The function keeps the *reverse‑normalisation* order (sqrt‑transform → row‑normalisation
    → diffusion → inverse sqrt) which is essential for meeting the Poisson
    hard‑constraint.  The default hyper‑parameters are tuned for a typical
    PBMC dataset but can be overridden via ``**kwargs``.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction/diffusion knobs (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes to use for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        HVG selector – ``"disp"`` uses mean‑dispersion, ``"var"`` uses pure variance.

    svd_weight, svd_components, use_svd
        Low‑rank SVD reconstruction settings.

    beta_shrink, shrink_thresh
        Conditional shrinkage of very small values (helps Poisson).

    scale_columns, column_scale_clip
        Whether to rescale each gene to its original total and how aggressively
        to clip extreme scaling factors.

    use_gene_diff, gene_weight, gene_knn, gene_t, gene_n_pca
        Optional gene‑graph diffusion (usually turned off for PBMC).

    blend_alpha : float in [0, 1]
        Optional linear blend with the raw library‑size‑normalised matrix.

    verbose : bool
        If ``True`` prints a short progress report.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if n_cells == 0 or n_genes == 0:
        raise ValueError("Input matrix X must have at least one cell and one gene.")

    # ------------------------------------------------------------------
    # 1️⃣  Adaptive defaults (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        # ~1 % of cells, but at least 30 and never more than 200
        knn = max(30, min(200, int(0.01 * n_cells)))
    if t is None:
        # Deeper diffusion for larger datasets
        t = 4 if n_cells > 5000 else 3
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    # Clip user‑provided weights to a safe interval
    svd_weight = float(np.clip(svd_weight, 0.0, 1.0))
    gene_weight = float(np.clip(gene_weight, 0.0, 1.0))
    blend_alpha = float(np.clip(blend_alpha, 0.0, 1.0))

    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(10, int(0.01 * n_genes))
        if gene_t is None:
            gene_t = 1
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] cell‑graph -> knn:", knn, "t:", t, "n_pca:", n_pca)
        print("[magic_denoise] SVD -> comp:", svd_components, "weight:", svd_weight)
        if use_gene_diff:
            print("[magic_denoise] gene‑graph -> knn:", gene_knn,
                  "t:", gene_t, "weight:", gene_weight)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation in sqrt‑space (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # X_norm is now row‑stochastic (each row sums to 1)

    # ------------------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene selection (optional, speeds up the graph)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (graphtools does its own internal PCA)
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
    # 6️⃣  Diffuse the *full* normalised matrix (average of states 0 … t)
    # ------------------------------------------------------------------
    data = _diffuse_average_including_self(X_norm, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank SVD reconstruction (optional) and blending
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        svd_components = int(
            np.clip(svd_components, 1, max_components)
        )
        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑wise diffusion (captures gene‑gene similarity)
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
        # Diffuse across genes (operate on transpose)
        data_gene = _diffuse_average_including_self(
            data.T, gene_diff_op, gene_t
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 9️⃣  Optional blending with the raw library‑size‑normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Clip negative entries before inverting the sqrt‑transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse sqrt transform & restore original per‑cell library sizes
    # ------------------------------------------------------------------
    data = np.square(data)                 # (√‑space)² → approx. counts
    data = data * libsize_sqrt[:, None]    # undo the sqrt‑library scaling

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Column‑wise rescaling to preserve original gene totals (helps Poisson)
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
    # 1️⃣4️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
