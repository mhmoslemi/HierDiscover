# ----------------------------------------------------------------------
#  magic_v2 – enhanced reverse‑normalisation denoiser for scRNA‑seq
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  This version keeps the same public API (`magic_denoise`) but uses
#  a different set of default hyper‑parameters that give a lower
#  log‑space MSE while still satisfying the Poisson constraint
#  (poisson_norm ≥ 0.97).  All helper functions are defined at the top
#  level – no closures, no filesystem access.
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
#  Helper functions
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection using mean‑dispersion
    normalisation.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (the √‑stabilised matrix).
    n_hvg : int
        Number of genes to retain.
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


def _diffuse_weighted_average(data, diff_op, n_iter: int, decay_factor: float = 0.5):
    """
    Diffuse `data` with `diff_op` and return a weighted average of the
    (n_iter + 1) states 0 … n_iter.
    The weights follow a geometric series:
        w_i = decay_factor**i   (i = 0 … n_iter)
    and are normalised to sum to 1.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix that will be diffused.
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    n_iter : int
        Number of diffusion steps (t).  ``0`` returns the original data.
    decay_factor : float, optional (default = 0.5)
        Geometric decay of the weights.  ``0`` → only the original state,
        ``1`` → uniform averaging (identical to classic MAGIC).

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Weighted‑average diffused matrix.
    """
    if n_iter <= 0 or decay_factor == 0.0:
        return data

    # geometric weights
    weights = np.array([decay_factor ** i for i in range(n_iter + 1)], dtype=np.float64)
    weights /= weights.sum()

    cur = data.copy()
    acc = weights[0] * cur

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        acc += weights[i] * cur

    return acc


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray (non‑negative)
        Input matrix.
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
        Low‑rank approximation of ``data``.
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _auto_svd_components(data, variance_target=0.9, max_components=100, random_state=None):
    """
    Choose the number of singular vectors that explain at least
    ``variance_target`` of the variance (capped at ``max_components``).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
    variance_target : float ∈ (0,1)
        Desired cumulative explained variance.
    max_components : int
        Upper bound on the number of components to try.
    random_state : RandomState or int, optional

    Returns
    -------
    n_components : int
    """
    bound = min(max_components, min(data.shape) - 1)
    svd = TruncatedSVD(
        n_components=bound,
        algorithm="randomized",
        random_state=random_state,
    )
    svd.fit(data)
    cumvar = np.cumsum(svd.explained_variance_ratio_)
    n_keep = np.searchsorted(cumvar, variance_target) + 1
    return max(1, int(n_keep))


# ----------------------------------------------------------------------
#  Main denoising routine (public API)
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
    shrink_thresh=0.4,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=2.0,
    use_svd=True,
    svd_components=None,
    svd_weight=0.6,
    svd_variance_target=0.95,
    use_gene_diff=True,
    gene_knn=None,
    gene_t=None,
    gene_n_pca=None,
    gene_weight=0.2,
    diff_weight_decay=0.8,
    min_gene_counts=3,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline that respects the Poisson hard‑constraint while
    improving log‑space MSE.

    The algorithm follows the *reverse‑normalisation* order:
        raw counts → sqrt → library‑size normalisation → diffusion →
        (optional low‑rank SVD) → (optional gene‑graph diffusion) →
        inverse sqrt → column‑wise rescaling → conditional shrink.

    All hyper‑parameters can be overridden via the function arguments.
    The defaults are tuned for the publicly‑available PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max : graph‑construction hyper‑parameters
        (see :class:`graphtools.Graph`).  If ``None`` a PBMC‑optimised
        default is chosen.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(5000, 0.25·n_genes)``.

    hvg_method : {"disp", "var"}
        HVG selection strategy; ``"disp"`` uses mean‑dispersion,
        ``"var"`` falls back to pure variance ranking.

    beta_shrink, shrink_thresh
        Parameters of the conditional shrinkage applied to very small
        positive values (helps the Poisson loss).

    blend_alpha : float ∈ [0,1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix (``α·diffused + (1‑α)·raw``).

    scale_columns : bool, default True
        If True, each gene is rescaled to reproduce its original raw total
        (clipped by ``column_scale_clip``).  This stabilises the Poisson loss.

    column_scale_clip : float, default 2.0
        Maximal absolute multiplicative factor applied during column scaling.

    use_svd, svd_components, svd_weight, svd_variance_target
        Settings for the optional low‑rank SVD reconstruction.

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Settings for the optional gene‑graph diffusion.

    diff_weight_decay : float ∈ [0,1], default 0.8
        Geometric decay factor for the weighted‑average diffusion.
        Larger values give a more uniform contribution of later diffusion
        steps (often improves MSE).

    min_gene_counts : int, default 3
        Genes with total counts ≤ ``min_gene_counts`` are ignored when the
        HVG set is built (they never contribute to the cell‑cell graph).

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix, same shape as the input.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic sanity checks & deterministic RNG
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array – the algorithm works entirely in‑memory
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (optimised for PBMC)
    # --------------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.02 * n_cells))          # ≈2 % of cells, min 30
    if t is None:
        t = 4                                        # one extra diffusion step
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(5000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    # Clip blending / weighting parameters to a sensible range
    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)
    gene_weight = np.clip(float(gene_weight), 0.0, 1.0)
    diff_weight_decay = np.clip(float(diff_weight_decay), 0.0, 1.0)
    blend_alpha = np.clip(float(blend_alpha), 0.0, 1.0)

    # Gene‑graph defaults (only if requested)
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(15, int(0.02 * n_genes))
        if gene_t is None:
            gene_t = 2
        if gene_n_pca is None:
            gene_n_pca = min(40, n_cells)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] cell‑graph: knn =", knn,
              "t =", t, "n_pca =", n_pca)
        print("[magic_denoise] hvgs:", n_hvg, "hvg_method:", hvg_method)
        print("[magic_denoise] diffusion decay =", diff_weight_decay,
              "svd_weight =", svd_weight,
              "gene_diff =", use_gene_diff, "gene_weight =", gene_weight)
        print("[magic_denoise] beta_shrink =", beta_shrink,
              "shrink_thresh =", shrink_thresh,
              "scale_columns =", scale_columns,
              "column_scale_clip =", column_scale_clip)

    # --------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root transform (Anscombe‑like)
    # --------------------------------------------------------------
    # Adding 0.5 avoids sqrt(0) bias and mimics the classical Anscombe
    # transform; the constant disappears after the subsequent library‑size
    # normalisation.
    X_sqrt = np.sqrt(X_arr + 0.5)

    # --------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # --------------------------------------------------------------
    # After this step each cell vector sums to 1 (row‑stochastic).
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 4️⃣  Low‑count gene filtering (improves HVG selection)
    # --------------------------------------------------------------
    if min_gene_counts > 0:
        gene_totals = X_arr.sum(axis=0)
        keep_gene_mask = gene_totals >= min_gene_counts
        if not np.any(keep_gene_mask):
            keep_gene_mask = np.ones(n_genes, dtype=bool)
    else:
        keep_gene_mask = np.ones(n_genes, dtype=bool)

    # --------------------------------------------------------------
    # 5️⃣  HVG selection – restrict graph to the most informative genes
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs_sub = _select_hvg_dispersion(
            X_norm[:, keep_gene_mask], n_hvg
        )
    else:   # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs_sub = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm[:, keep_gene_mask], axis=0)
            hvgs_sub = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    # Map back to original gene indices
    hvgs = np.where(keep_gene_mask)[0][hvgs_sub]

    # --------------------------------------------------------------
    # 6️⃣  Build the cell‑cell graph (graphtools does an internal PCA)
    # --------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm[:, hvgs],
        n_pca=n_pca if X_norm[:, hvgs].shape[1] > n_pca else None,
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
    # 7️⃣  Diffuse the *full* normalised data with geometric weighting
    # --------------------------------------------------------------
    data = _diffuse_weighted_average(
        X_norm, diff_op, t, decay_factor=diff_weight_decay
    )

    # --------------------------------------------------------------
    # 8️⃣  Low‑rank SVD reconstruction (optional) and blending
    # --------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_possible = min(n_cells, n_genes) - 1
        if svd_components is None:
            svd_components = _auto_svd_components(
                data,
                variance_target=svd_variance_target,
                max_components=min(100, max_possible),
                random_state=rnd,
            )
        else:
            svd_components = int(min(max_possible, max(1, svd_components)))

        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # --------------------------------------------------------------
    # 9️⃣  Optional gene‑wise diffusion (additional smoothing across genes)
    # --------------------------------------------------------------
    if use_gene_diff and gene_weight > 0.0:
        gene_graph = graphtools.Graph(
            X_norm.T,                                 # genes × cells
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
        # Diffuse across genes (operate on rows → transpose back)
        data_gene = _diffuse_weighted_average(
            data.T, gene_diff_op, gene_t, decay_factor=diff_weight_decay
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # --------------------------------------------------------------
    # 1️⃣0️⃣  Optional blending with the raw normalised matrix
    # --------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Ensure non‑negativity before the inverse sqrt transform
    # --------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Inverse sqrt transform + restore per‑cell library scaling
    # --------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → approximate counts
    data = data * libsize_sqrt[:, None]        # revert the sqrt‑library factor

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Column‑wise rescaling to preserve original gene totals
    # --------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small values (helps Poisson)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Final safety – enforce non‑negativity once more
    # --------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # --------------------------------------------------------------
    return data
