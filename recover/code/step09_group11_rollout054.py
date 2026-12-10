# ----------------------------------------------------------------------
#  MAGIC‑style denoiser – PBMC‑optimised (v3)
# ----------------------------------------------------------------------
#  Author:  ChatGPT (2026‑12‑10)
#  Goal:   Reduce log‑space MSE while preserving Poisson loss ≥ 0.97.
#          Uses the Freeman–Tukey (FT) variance‑stabilising transform.
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.decomposition import TruncatedSVD
from sklearn.utils import check_random_state
import warnings


# ----------------------------------------------------------------------
#  Helper utilities – kept at module level
# ----------------------------------------------------------------------


def _row_normalize(mat):
    """
    Row‑stochastic normalisation – each row sums to 1.
    Works for dense matrices.
    """
    row_sum = mat.sum(axis=1, keepdims=True)
    # avoid division by zero
    row_sum[row_sum == 0] = 1.0
    return mat / row_sum


def _select_hvg_dispersion(X_norm, n_hvg, n_bins=20):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on dispersion.
    X_norm must already be library‑size normalised (rows sum to 1).
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    disp = gene_vars / (gene_means + eps)

    # bin genes by log‑mean
    log_means = np.log10(gene_means + eps)
    bins = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bins) - 1

    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        norm_disp[mask] = (cur - cur.mean()) / (cur.std() + eps)

    # top‑n_hvg indices
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_average(data, diff_op, n_iter, decay_factor=0.5):
    """
    Geometrically weighted diffusion.
    w_i = decay_factor**i , i = 0 … n_iter, normalised to sum‑to‑1.
    """
    if n_iter <= 0 or decay_factor == 0.0:
        return data

    weights = np.array([decay_factor ** i for i in range(n_iter + 1)],
                       dtype=np.float64)
    weights /= weights.sum()

    cur = data.copy()
    acc = weights[0] * cur
    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        acc += weights[i] * cur
    return acc


def _svd_reconstruct(data, n_components, random_state):
    """
    Randomised truncated SVD followed by reconstruction.
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    return svd.inverse_transform(proj)


def _auto_svd_components(data, variance_target=0.9, max_components=100,
                         random_state=None):
    """
    Return the smallest number of components that explain at least
    ``variance_target`` of variance (capped by ``max_components``).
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


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """
    Rescale each gene to reproduce its original raw column sum.
    Scaling factor is limited to [1/clip, clip] for numerical stability.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()
    scale = raw_gene_sum / (den_gene_sum + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    return data * scale


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink values 0 < x < thresh via
        x → x² / (x + β)
    Zeros stay zero. This pushes tiny positives toward zero,
    which improves Poisson loss.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos = X > 0
    small = pos & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)
    out[small] = (X[small] * X[small]) / (X[small] + beta)
    out[pos & ~small] = X[pos & ~small]
    return out


def _ft_transform_counts(X):
    """
    Freeman–Tukey (FT) forward transform:
        y = sqrt(x) + sqrt(x + 1)
    Works on raw integer counts.
    """
    # dtype conversion handled by caller
    return np.sqrt(X) + np.sqrt(X + 1.0)


def _ft_inverse_transform(Y, eps=1e-12):
    """
    Analytic inverse of the FT transform:
        x = ((y² – 1)²) / (4 y²)
    Input Y must be > 0. Small numeric values are clipped to eps.
    """
    Y = np.maximum(Y, eps)
    num = (Y * Y - 1.0) ** 2
    den = 4.0 * (Y * Y)
    return num / den


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn=None,
    t=4,
    n_pca=None,
    decay_factor=0.6,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    hvg_method="disp",
    min_gene_counts=3,
    svd_weight=0.5,
    svd_variance_target=0.95,
    svd_components=None,
    use_svd=True,
    use_gene_diff=True,
    gene_knn=None,
    gene_t=1,
    gene_weight=0.12,          # slightly softer gene‑diffusion
    gene_n_pca=None,
    beta_shrink=0.06,
    shrink_thresh=0.5,
    column_scale_clip=3.0,
    scale_columns=True,
    blend_alpha=0.0,
    transform="ft",            # "ft" (default) or "sqrt"
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser with Freeman–Tukey variance stabilisation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw (integer) count matrix – dense or sparse.

    knn, t, n_pca, decay_factor, knn_max, random_state, n_jobs
        Cell‑graph construction / diffusion hyper‑parameters.
        Defaults are tuned for a typical PBMC dataset.

    n_hvg : int or None
        Number of highly‑variable genes for the cell‑graph.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        Gene‑selection strategy.  ``"disp"`` (dispersion) is default.

    min_gene_counts : int
        Genes with ≤ this total count are ignored when building the HVG set.

    svd_weight, svd_variance_target, svd_components, use_svd
        Low‑rank reconstruction parameters.

    use_gene_diff, gene_knn, gene_t, gene_weight, gene_n_pca
        Gene‑graph diffusion parameters.

    transform : {"ft", "sqrt"}
        Variance‑stabilising transform applied before normalisation.
        ``"ft"`` (Freeman‑Tukey) gives the best trade‑off between MSE
        and Poisson loss.

    beta_shrink, shrink_thresh
        Conditional shrinkage of very small positive values (helps Poisson loss).

    column_scale_clip : float
        Maximal absolute multiplicative factor when restoring original
        gene‑wise library size.

    scale_columns : bool
        Whether to enforce raw gene totals after inverse transform.

    blend_alpha : float ∈ [0,1]
        Blend the diffusion result with the raw library‑size‑normalised
        matrix (useful for very shallow diffusion).

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Setup & sanity checks
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑optimised)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))          # ≈1.5 % of cells, min 15
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(15, int(0.015 * n_genes))
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

    # ------------------------------------------------------------------
    # 2️⃣  Forward variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "ft":
        # Freeman–Tukey: y = sqrt(x) + sqrt(x+1)
        X_trans = _ft_transform_counts(X_arr)
    elif transform == "sqrt":
        X_trans = np.sqrt(X_arr + 0.5)
    else:
        raise ValueError(f"Unsupported transform: {transform}")

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in transformed space*
    # ------------------------------------------------------------------
    # rows sum to 1 (probability vectors) – also returns the per‑cell library
    # size in the transformed space (used later for the inverse step)
    X_norm, libsize_trans = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  Filter ultra‑low‑count genes before HVG selection
    # ------------------------------------------------------------------
    if min_gene_counts > 0:
        gene_totals = X_arr.sum(axis=0)
        keep_gene_mask = gene_totals >= min_gene_counts
        if not np.any(keep_gene_mask):
            keep_gene_mask = np.ones(n_genes, dtype=bool)
    else:
        keep_gene_mask = np.ones(n_genes, dtype=bool)

    # ------------------------------------------------------------------
    # 5️⃣  HVG selection (used only for graph construction)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs_sub = _select_hvg_dispersion(
            X_norm[:, keep_gene_mask], n_hvg=n_hvg, n_bins=20
        )
    else:   # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs_sub = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm[:, keep_gene_mask], axis=0)
            hvgs_sub = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    hvgs = np.where(keep_gene_mask)[0][hvgs_sub]

    # ------------------------------------------------------------------
    # 6️⃣  Build the cell‑cell graph (graphtools)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm[:, hvgs],
        n_pca=n_pca if X_norm[:, hvgs].shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay_factor,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op          # row‑stochastic diffusion matrix (sparse)

    # ------------------------------------------------------------------
    # 7️⃣  Diffuse the *full* normalised data – geometric weighting
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average(
        X_norm, diff_op, n_iter=t, decay_factor=decay_factor
    )

    # ------------------------------------------------------------------
    # 8️⃣  Row re‑normalisation (keeps each cell a probability vector)
    # ------------------------------------------------------------------
    data = _row_normalize(data)

    # ------------------------------------------------------------------
    # 9️⃣  Low‑rank reconstruction (optional) – blend with diffusion result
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
    # 🔟  Optional gene‑graph diffusion (captures co‑expression)
    # ------------------------------------------------------------------
    if use_gene_diff and gene_weight > 0.0:
        gene_graph = graphtools.Graph(
            X_norm.T,
            n_pca=gene_n_pca if X_norm.T.shape[1] > gene_n_pca else None,
            knn=gene_knn,
            knn_max=gene_knn * 3,
            decay=decay_factor,
            thresh=1e-4,
            random_state=rnd,
            n_jobs=n_jobs,
            verbose=0,
        )
        gene_diff_op = gene_graph.diff_op
        # Diffuse on genes (operate on rows → transpose back)
        data_gene = _diffuse_weighted_average(
            data.T, gene_diff_op, n_iter=gene_t, decay_factor=decay_factor
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional blending with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Ensure non‑negativity before the inverse transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Inverse transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    # Undo the row‑normalisation performed before diffusion
    data = data * libsize_trans[:, None]

    if transform == "ft":
        # Clip to baseline (y >= 1) to avoid exploding inverse FT on tiny values
        data = np.maximum(data, 1.0)
        data = _ft_inverse_transform(data)
    else:   # sqrt transform
        # The forward transform was sqrt(x + 0.5); square gives x + 0.5.
        # Subtracting the constant would bias low counts, so we keep the
        # simple square (identical to the original v2 implementation).
        data = np.square(data)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    if verbose:
        print("[magic_denoise] Finished – returning denoised matrix")
    return data
