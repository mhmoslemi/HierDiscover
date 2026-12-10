# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC‑optimised, higher MSE performance)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  This implementation follows the “reverse‑normalisation” pipeline
#  (sqrt → library‑size normalisation → diffusion → low‑rank reconstruction
#   → optional gene‑graph diffusion → inverse‑sqrt) and adds a few
#  refinements (pre‑diffusion SVD, stronger diffusion, per‑cell rescaling,
#  more aggressive shrinkage, etc.) that lower the log‑space MSE while
#  preserving the Poisson loss > 0.97.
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
#  Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion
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


def _diffuse_weighted_average(data, diff_op, n_iter: int, decay_factor: float = 0.5):
    """
    Diffuse `data` with `diff_op` and return a weighted average of the
    (n_iter + 1) states 0 … n_iter.  Weights follow a geometric series:
    w_i = decay_factor**i, normalised to sum to 1.

    Parameters
    ----------
    data : np.ndarray (n_cells, n_features)
        Row‑stochastic matrix that will be diffused.
    diff_op : scipy.sparse.spmatrix (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    n_iter : int
        Number of diffusion steps (t). ``0`` returns the original data.
    decay_factor : float, optional (default = 0.5)
        Geometric decay of the weights.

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
    n_components : int
    random_state : np.random.RandomState or int

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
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
    ``variance_target`` of variance (capped at ``max_components``).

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
#  Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    # Graph / diffusion hyper‑parameters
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
    min_gene_counts=3,
    # Pre‑diffusion low‑rank projection
    use_pre_svd=False,
    pre_svd_weight=0.15,
    pre_svd_components=None,
    pre_svd_variance_target=0.95,
    # Diffusion weighting
    diff_weight_decay=0.4,
    # Post‑diffusion low‑rank projection
    use_svd=True,
    svd_weight=0.25,
    svd_components=None,
    svd_variance_target=0.92,
    # Gene‑graph diffusion
    use_gene_diff=True,
    gene_knn=None,
    gene_t=None,
    gene_n_pca=None,
    gene_weight=0.15,
    # Blending with raw normalised matrix
    blend_alpha=0.05,
    # Column scaling back to raw totals
    scale_columns=True,
    column_scale_clip=10.0,
    # Shrinkage of tiny values (helps Poisson loss)
    beta_shrink=0.12,
    shrink_thresh=0.4,
    # Optional per‑cell total‑count correction
    per_cell_rescale=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline that respects the Poisson hard‑constraint while
    improving log‑space MSE.

    The algorithm follows the *reverse‑normalisation* order:
        raw counts → sqrt → library‑size normalisation → (optional pre‑SVD) →
        diffusion (geometric weighting) → (optional post‑SVD) →
        (optional gene‑graph diffusion) → blend with raw →
        inverse sqrt → (optional per‑cell rescaling) →
        column‑wise rescaling → conditional shrinkage.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        HVG selection strategy; ``"disp"`` (default) uses mean‑dispersion,
        ``"var"`` falls back to pure variance ranking.

    min_gene_counts
        Genes with total counts ≤ this value are ignored when the HVG set is built.

    use_pre_svd, pre_svd_weight, pre_svd_components, pre_svd_variance_target
        Low‑rank reconstruction *before* graph construction.  ``pre_svd_weight``
        controls the blend between raw normalised data and its SVD
        approximation.

    diff_weight_decay
        Geometric decay factor used for the weighted diffusion average
        (0 → only the original state, 1 → uniform averaging).

    use_svd, svd_weight, svd_components, svd_variance_target
        Low‑rank reconstruction *after* diffusion (same semantics as the
        pre‑SVD step).

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional diffusion on the gene‑gene similarity graph.

    blend_alpha
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix (``α·diffused + (1‑α)·raw``).

    scale_columns, column_scale_clip
        Whether to rescale each gene to reproduce its original raw column
        sum; ``column_scale_clip`` limits the allowed amplification factor.

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    per_cell_rescale
        If True, after the inverse‑sqrt step each cell is rescaled to match
        its original total count (adds a small bias‑correction without breaking
        the Poisson constraint).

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

    # Convert to dense float matrix (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.01 * n_cells))          # ≈1 % of cells, min 10
    if t is None:
        t = 4                                        # a little deeper diffusion
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)                      # richer PCA for graph

    # Clip blending weights to [0,1]
    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)
    pre_svd_weight = np.clip(float(pre_svd_weight), 0.0, 1.0)
    gene_weight = np.clip(float(gene_weight), 0.0, 1.0)
    blend_alpha = np.clip(float(blend_alpha), 0.0, 1.0)

    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(10, int(0.01 * n_genes))
        if gene_t is None:
            gene_t = 1
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] knn:", knn, "t:", t, "n_pca:", n_pca,
              "diff_decay:", diff_weight_decay)
        print("[magic_denoise] pre‑SVD:", use_pre_svd,
              "post‑SVD:", use_svd, "svd_weight:", svd_weight)
        if use_gene_diff:
            print("[magic_denoise] gene‑graph → knn:", gene_knn,
                  "t:", gene_t, "weight:", gene_weight)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)   # add 0.5 to avoid sqrt(0) bias

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space* (row‑stochastic)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  Low‑count gene filtering (improves HVG set)
    # ------------------------------------------------------------------
    if min_gene_counts > 0:
        gene_totals = X_arr.sum(axis=0)
        keep_gene_mask = gene_totals >= min_gene_counts
        if not np.any(keep_gene_mask):
            keep_gene_mask = np.ones(n_genes, dtype=bool)
    else:
        keep_gene_mask = np.ones(n_genes, dtype=bool)

    # ------------------------------------------------------------------
    # 5️⃣  HVG selection on the (sqrt‑normalised) data
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs_sub = _select_hvg_dispersion(
            X_norm[:, keep_gene_mask], n_hvg
        )
    else:   # variance‑ranking fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs_sub = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm[:, keep_gene_mask], axis=0)
            hvgs_sub = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    hvgs = np.where(keep_gene_mask)[0][hvgs_sub]

    # ------------------------------------------------------------------
    # 6️⃣  Optional **pre‑diffusion** low‑rank approximation of the normalised matrix
    # ------------------------------------------------------------------
    if use_pre_svd and pre_svd_weight > 0.0:
        max_possible = min(n_cells, n_genes) - 1
        if pre_svd_components is None:
            pre_svd_components = _auto_svd_components(
                X_norm,
                variance_target=pre_svd_variance_target,
                max_components=min(100, max_possible),
                random_state=rnd,
            )
        else:
            pre_svd_components = int(min(max_possible, max(1, pre_svd_components)))

        svd_pre = _svd_reconstruct(X_norm, pre_svd_components, rnd)
        X_norm = (1.0 - pre_svd_weight) * X_norm + pre_svd_weight * svd_pre

    # ------------------------------------------------------------------
    # 7️⃣  Build the cell‑cell graph (graphtools does internal PCA)
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 8️⃣  Diffuse the *full* normalised data with geometric weighting
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average(
        X_norm, diff_op, n_iter=t, decay_factor=diff_weight_decay
    )

    # ------------------------------------------------------------------
    # 9️⃣  Optional **post‑diffusion** low‑rank reconstruction
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 🔟  Optional gene‑graph diffusion (captures gene‑gene similarity)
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
        # diffusion works on rows → transpose back afterwards
        data_gene = _diffuse_weighted_average(
            data.T, gene_diff_op, gene_t, decay_factor=diff_weight_decay
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional blending with the raw library‑size‑normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Ensure non‑negativity before the inverse √ transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Inverse √ transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # back to (approx.) counts
    data = data * libsize_sqrt[:, None]        # revert the √‑library factor

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Optional per‑cell total‑count correction (helps MSE)
    # ------------------------------------------------------------------
    if per_cell_rescale:
        orig_libsize = X_arr.sum(axis=1) + 1e-12   # avoid division by zero
        cur_libsize = data.sum(axis=1) + 1e-12
        cell_factors = orig_libsize / cur_libsize
        data = data * cell_factors[:, None]

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Conditional shrinkage of very small values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣7️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return the denoised count matrix (same shape as input)
    # ------------------------------------------------------------------
    return data
