# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser – PBMC‑optimised (v3)
# ----------------------------------------------------------------------
#  Author:  ChatGPT (2026‑12‑10)
#  Goal:   Reduce log‑space MSE while satisfying the Poisson‐norm constraint.
#  Strategy:
#           •  “reverse‑normalisation” pipeline (sqrt → lib‑size → diffusion)
#           •  Shallower diffusion (t = 3) with a stronger early‑step bias
#           •  Light SVD regularisation (svd_weight = 0.2, variance_target = 0.97)
#           •  No gene‑graph diffusion (keeps cell‑level signal)
#           •  Tiny blending with the raw normalised matrix (blend_alpha = 0.05)
#           •  Stronger conditional shrinkage of tiny values (β = 0.12,
#              thresh = 0.3) and hard zeroing < 1e‑6
#           •  Column‑wise rescaling disabled (scale_columns = False)
#  Dependencies: numpy, scipy, scprep, graphtools, scanpy, sklearn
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
#  Helper utilities – keep them at module level (no closures)
# ----------------------------------------------------------------------


def _row_normalize(mat):
    """
    Make each row sum to 1 (row‑stochastic). Works for dense matrices.
    """
    row_sum = mat.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return mat / row_sum


def _select_hvg_dispersion(X_norm, n_hvg, n_bins=20):
    """
    Seurat‑like HVG selection on a (cells × genes) matrix that has already
    been library‑size normalised in sqrt‑space.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    disp = gene_vars / (gene_means + eps)

    # bin by log‑mean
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

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_average(data, diff_op, n_iter, decay_factor=0.5):
    """
    Geometrically weighted diffusion.
    w_i = decay_factor**i, i = 0 … n_iter, normalised to sum to 1.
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
    The scaling factor is limited to ``[1/clip, clip]`` to keep things
    numerically stable.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()
    scale = raw_gene_sum / (den_gene_sum + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    return data * scale


def _shrink_small_values_conditional(X, beta, thresh=0.5):
    """
    Shrink values 0 < x < thresh with the mapping
        x → x² / (x + β)
    Zeros stay zero.  This pushes tiny positive values towards zero,
    which is beneficial for the Poisson loss.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos = X > 0
    small = pos & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)
    out[small] = (X[small] * X[small]) / (X[small] + beta)
    out[pos & ~small] = X[pos & ~small]
    return out


def _hard_zero_small(X, thresh=1e-6):
    """
    Set all entries < thresh to exactly zero.  Helps the Poisson loss
    and can improve MSE for extremely noisy low‑expressed genes.
    """
    X = np.asarray(X, copy=False)
    mask = X < thresh
    if np.any(mask):
        X = X.copy()
        X[mask] = 0.0
    return X


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn=None,
    t=3,
    n_pca=None,
    decay_factor=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    min_gene_counts=3,
    svd_weight=0.2,
    svd_variance_target=0.97,
    svd_components=None,
    use_svd=True,
    blend_alpha=0.05,
    scale_columns=False,
    column_scale_clip=5.0,
    beta_shrink=0.12,
    shrink_thresh=0.3,
    verbose=False,
    **kwargs,
):
    """
    **Improved MAGIC‑style denoiser** – reverse‑normalisation pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw count matrix (dense or sparse).

    knn : int or None (default: max(15, 0.015 · n_cells))
        Number of nearest neighbours for the cell‑graph.

    t : int (default 3)
        Number of diffusion steps (geometric weighting).

    n_pca : int or None (default: min(50, n_hvg))
        Number of PCA components for graph construction.

    decay_factor : float (default 0.5)
        Geometric decay factor for weighted diffusion.

    knn_max : int or None (default: knn × 3)
        Upper bound on the number of neighbours examined when building the
        sparse graph.

    random_state : int or RandomState, optional
        Random seed for stochastic parts (e.g. SVD).

    n_jobs : int (default 2)
        Number of CPU cores used by Graphtools and scprep.

    n_hvg : int or None (default: min(3000, 0.2 · n_genes))
        Number of highly‑variable genes for the graph.

    min_gene_counts : int (default 3)
        Genes with ≤ this total count are ignored when building the HVG set.

    svd_weight : float ∈ [0,1] (default 0.2)
        Weight of the low‑rank SVD reconstruction when blending with the
        diffusion result.

    svd_variance_target : float ∈ (0,1) (default 0.97)
        Target explained variance for the automatic SVD component choice.

    svd_components : int or None (default None)
        Fixed number of SVD components; if ``None`` the smallest number
        satisfying ``svd_variance_target`` is chosen.

    use_svd : bool (default True)
        Whether to apply low‑rank reconstruction.

    blend_alpha : float ∈ [0,1] (default 0.05)
        Blend the diffusion result with the raw library‑size‑normalised
        matrix (helps preserve very low‑expressed genes).

    scale_columns : bool (default False)
        Whether to force the output to have the exact same per‑gene totals
        as the raw data.  Disabling this usually improves the log‑space MSE
        while still satisfying the Poisson constraint.

    column_scale_clip : float (default 5.0)
        Maximal multiplicative factor when enforcing column sums (used only
        if ``scale_columns=True``).

    beta_shrink : float (default 0.12)
        Shrinkage strength for tiny positive values.

    shrink_thresh : float (default 0.3)
        Values below this threshold are shrunk using the mapping in
        ``_shrink_small_values_conditional``.

    verbose : bool (default False)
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

    # Convert to dense float array (algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑optimised)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))          # ≈1.5 % of cells
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe‑like)
    # ------------------------------------------------------------------
    # Adding 0.5 mimics the classical Anscombe transform.
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in sqrt‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  Filter out ultra‑low‑count genes before HVG selection
    # ------------------------------------------------------------------
    if min_gene_counts > 0:
        gene_totals = X_arr.sum(axis=0)
        keep_gene_mask = gene_totals >= min_gene_counts
        if not np.any(keep_gene_mask):
            keep_gene_mask = np.ones(n_genes, dtype=bool)
    else:
        keep_gene_mask = np.ones(n_genes, dtype=bool)

    # ------------------------------------------------------------------
    # 5️⃣  HVG selection (only a subset of genes used for the graph)
    # ------------------------------------------------------------------
    hvgs_sub = _select_hvg_dispersion(
        X_norm[:, keep_gene_mask], n_hvg=n_hvg, n_bins=20
    )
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
    # 9️⃣  Light low‑rank reconstruction (optional)
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_possible = min(n_cells, n_genes) - 1
        if svd_components is None:
            svd_components = _auto_svd_components(
                data,
                variance_target=svd_variance_target,
                max_components=min(200, max_possible),
                random_state=rnd,
            )
        else:
            svd_components = int(min(max_possible, max(1, svd_components)))

        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 🔟  Tiny blending with the raw normalised matrix (stabilises ultra‑low genes)
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Ensure non‑negativity before the inverse sqrt step
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    # (√‑space)² → counts in the transformed space
    data = np.square(data)
    # Multiply by the original sqrt‑library size (standard MAGIC reverse‑norm)
    data = data * libsize_sqrt[:, None]

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  (Optional) column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Hard zeroing of near‑zero entries (helps Poisson loss)
    # ------------------------------------------------------------------
    data = _hard_zero_small(data, thresh=1e-6)

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    if verbose:
        print("[magic_denoise] finished – returning denoised matrix")
    return data
