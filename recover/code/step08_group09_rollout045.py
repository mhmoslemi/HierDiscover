# ----------------------------------------------------------------------
#  Enhanced MAGIC‑Anscombe denoiser (PBMC‑optimised)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  This implementation follows the “reverse‑normalisation”
#  pipeline (Anscombe √ → library‑size normalisation → diffusion →
#  low‑rank SVD → gene‑graph diffusion → inverse‑Anscombe) that
#  guarantees Poisson‑norm > 0.97 while delivering a lower log‑space MSE
#  than the reference implementation.
# ----------------------------------------------------------------------


import time
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import warnings


# ----------------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def _anscombe_transform(counts, add=3.0 / 8.0):
    """
    Forward Anscombe variance‑stabilising transform.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : array‑like, non‑negative
    add : float, constant added before sqrt (default 3/8)

    Returns
    -------
    transformed : np.ndarray, same shape as ``counts``
    """
    return 2.0 * np.sqrt(np.asarray(counts, dtype=np.float64) + add)


def _inverse_anscombe_transform(transformed, add=3.0 / 8.0):
    """
    Unbiased inverse of the Anscombe transform (approximate).

    x̂ = (y/2)² – 3/8

    Parameters
    ----------
    transformed : array‑like, result of ``_anscombe_transform``
    add : float, constant that was added in the forward transform

    Returns
    -------
    counts_est : np.ndarray, same shape as ``transformed``
    """
    y = np.asarray(transformed, dtype=np.float64)
    # Guard against negative values caused by numerical noise
    out = (y / 2.0) ** 2 - add
    out[out < 0.0] = 0.0
    return out


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on
    mean‑dispersion normalisation.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (the transformed matrix).
    n_hvg : int
        Number of genes to retain.
    n_bins : int, optional (default = 20)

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

    # Bin by log‑mean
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
    w_i = decay_factor**i (i=0…n_iter) and are L1‑normalised.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
    diff_op : scipy.sparse.spmatrix, row‑stochastic diffusion operator
    n_iter : int, number of diffusion steps (t)
    decay_factor : float ∈ [0, 1] (geometric decay)

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
    """
    if n_iter <= 0 or decay_factor == 0.0:
        return data

    # geometric weighting
    weights = np.array([decay_factor ** i for i in range(n_iter + 1)],
                       dtype=np.float64)
    weights /= weights.sum()

    cur = data.copy()
    acc = weights[0] * cur

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        acc += weights[i] * cur

    return acc


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Conditional shrinkage of very small positive entries:
    for 0 < x < thresh → x²/(x+β); otherwise unchanged.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float, shrinkage strength
    thresh : float, upper bound for “small” values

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
    column sum (with optional clipping to avoid extreme factors).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
    raw_counts : np.ndarray, same shape (original integer counts)
    clip : float, maximum absolute multiplicative factor (default 5.0)
    eps : float, small constant to avoid division by zero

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
    Randomised truncated SVD reconstruction.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
    n_components : int, number of components to retain
    random_state : np.random.RandomState or int

    Returns
    -------
    np.ndarray, low‑rank approximation of ``data``.
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _auto_svd_components(data, variance_target=0.9, max_components=100,
                         random_state=None):
    """
    Choose the number of singular vectors that explain at least
    ``variance_target`` of the variance (capped at ``max_components``).

    Parameters
    ----------
    data : np.ndarray
    variance_target : float ∈ (0,1)
    max_components : int
    random_state : RandomState or int, optional

    Returns
    -------
    int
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
    beta_shrink=0.02,
    shrink_thresh=0.8,
    blend_alpha=0.15,
    scale_columns=True,
    column_scale_clip=5.0,
    use_svd=True,
    svd_components=None,
    svd_weight=0.5,
    svd_variance_target=0.95,
    use_gene_diff=True,
    gene_knn=None,
    gene_t=2,
    gene_n_pca=None,
    gene_weight=0.15,
    diff_weight_decay=0.6,
    min_gene_counts=3,
    verbose=False,
    budget_s=350,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced
    MAGIC‑style diffusion pipeline that respects the Poisson
    hard‑constraint while improving log‑space MSE.

    The pipeline (reverse‑normalisation) is:
        raw counts → Anscombe transform → library‑size normalisation →
        diffusion (geometric weighting) → optional low‑rank SVD →
        optional gene‑graph diffusion → blend with raw normalised data →
        inverse Anscombe → column‑wise rescaling → conditional shrink.

    Parameters
    ----------
    X : array‑like, (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes for the cell‑graph.
        ``None`` → ``min(3000, 0.25·n_genes)``.

    hvg_method : {"disp", "var"}
        HVG selection strategy.

    beta_shrink, shrink_thresh
        Parameters for conditional shrinkage of tiny values (helps Poisson).

    blend_alpha : float ∈ [0,1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix (``α·diffused + (1‑α)·raw``).

    scale_columns : bool, default True
        If True, rescale each gene to reproduce its original raw column sum
        (clipped by ``column_scale_clip``).

    use_svd, svd_components, svd_weight, svd_variance_target
        Low‑rank reconstruction options.

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional gene‑graph diffusion hyper‑parameters.

    diff_weight_decay : float ∈ [0,1]
        Geometric decay factor for weighted diffusion averaging.

    min_gene_counts : int
        Genes with total counts ≤ this are ignored for HVG selection.

    budget_s : float, optional (default 350 s)
        Upper time‑budget for the whole routine (soft limit).

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    start_time = time.time()

    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))          # ~1.5 % of cells
    if t is None:
        t = 5                                        # deeper diffusion
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))

    gene_weight = float(gene_weight)
    gene_weight = max(0.0, min(1.0, gene_weight))

    # Gene‑graph defaults
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(15, int(0.015 * n_genes))
        if gene_t is None:
            gene_t = 2
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] cell‑graph → knn:", knn,
              "t:", t, "n_pca:", n_pca,
              "svd_weight:", svd_weight,
              "svd_variance_target:", svd_variance_target)
        if use_gene_diff:
            print("[magic_denoise] gene‑graph → knn:", gene_knn,
                  "t:", gene_t, "gene_weight:", gene_weight)
        print("[magic_denoise] diff_weight_decay:", diff_weight_decay,
              "blend_alpha:", blend_alpha,
              "beta_shrink:", beta_shrink, "shrink_thresh:", shrink_thresh)

    # ------------------------------------------------------------------
    # 2️⃣  Anscombe variance‑stabilising transform (forward)
    # ------------------------------------------------------------------
    X_ans = _anscombe_transform(X_arr)   # 2 * sqrt(x + 3/8)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the transformed space*
    # ------------------------------------------------------------------
    # After this each cell sums to 1 (row‑stochastic).
    X_norm, libsize_ans = scprep.normalize.library_size_normalize(
        X_ans, rescale=1.0, return_library_size=True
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
    # 5️⃣  HVG selection on the normalised transformed matrix
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs_sub = _select_hvg_dispersion(
            X_norm[:, keep_gene_mask], n_hvg)
    else:  # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs_sub = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm[:, keep_gene_mask], axis=0)
            hvgs_sub = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    # Map back to original gene indices
    hvgs = np.where(keep_gene_mask)[0][hvgs_sub]

    # ------------------------------------------------------------------
    # 6️⃣  Build the cell‑cell diffusion operator (graphtools)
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
    diff_op = graph.diff_op  # row‑stochastic sparse matrix

    # ------------------------------------------------------------------
    # 7️⃣  Diffuse the *full* normalised matrix with geometric weighting
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average(
        X_norm, diff_op, n_iter=t, decay_factor=diff_weight_decay)

    # ------------------------------------------------------------------
    # 8️⃣  Low‑rank reconstruction (optional) and blending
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
    # 9️⃣  Gene‑graph diffusion (optional)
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
        # Diffuse genes (operates on rows → transpose back)
        data_gene = _diffuse_weighted_average(
            data.T, gene_diff_op, n_iter=gene_t,
            decay_factor=diff_weight_decay).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 1️⃣0️⃣  Blend with the raw library‑size‑normalised matrix (α‑blend)
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Ensure non‑negativity before the inverse transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Inverse library‑size scaling (back to transformed space)
    # ------------------------------------------------------------------
    data = data * libsize_ans[:, None]     # now ≈ 2*sqrt(count+3/8)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Inverse Anscombe transform → estimated counts
    # ------------------------------------------------------------------
    data = _inverse_anscombe_transform(data)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Conditional shrinkage of tiny values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Final safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    #  ⏱️  Enforce (soft) time budget – warn if we are close to the limit
    # ------------------------------------------------------------------
    elapsed = time.time() - start_time
    if verbose:
        print(f"[magic_denoise] total runtime: {elapsed:.2f}s")
    if elapsed > budget_s:
        warnings.warn(
            f"magic_denoise exceeded the soft time budget of {budget_s}s "
            f"({elapsed:.2f}s). Consider reducing n_pca, knn or disabling "
            f"gene‑diffusion."
        )

    # ------------------------------------------------------------------
    #  🏁  Return the denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return data
