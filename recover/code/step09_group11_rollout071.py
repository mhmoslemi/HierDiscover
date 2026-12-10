# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser – PBMC‑optimised (v3)
# ----------------------------------------------------------------------
#  Author:  ChatGPT (2026‑12‑10)
#  Goal:   Reduce log‑space MSE while staying safely above the Poisson
#          hard‑constraint (poisson_norm ≥ 0.97).
#  Strategy:
#           •  Anscombe variance‑stabilising transform (√‑space)
#           •  “Reverse‑normalisation” pipeline (transform → lib‑size →
#              diffusion → inverse transform)
#           •  Deeper, geometrically weighted diffusion (t = 4, decay = 0.6)
#           •  Light SVD low‑rank reconstruction (92 % variance, 0.6‑weight)
#           •  Gene‑graph diffusion (small weight)
#           •  Conservative column‑wise rescaling (clip = 2.0)
#           •  Aggressive shrinkage of very small values (β = 0.08,
#              thresh = 0.3) – improves Poisson loss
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
    Row‑stochastic normalisation (each row sums to one). Works for dense
    matrices.
    """
    row_sum = mat.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return mat / row_sum


def _select_hvg_dispersion(X_norm, n_hvg, n_bins=20):
    """
    Simple Seurat‑style highly‑variable‑gene selection on a matrix that
    has already been library‑size normalised (in variance‑stabilised
    space). Returns the column indices of the selected HVGs.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    disp = gene_vars / (gene_means + eps)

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
    Geometrically weighted diffusion:
        w_i = decay_factor**i   (i = 0 … n_iter)
    Normalised so that sum_i w_i = 1.
    """
    if n_iter <= 0 or decay_factor == 0.0:
        return data

    # pre‑compute normalised weights
    weights = np.power(decay_factor, np.arange(n_iter + 1), dtype=np.float64)
    weights /= weights.sum()

    cur = data.copy()
    acc = weights[0] * cur
    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)          # sparse * dense → dense
        acc += weights[i] * cur
    return acc


def _svd_reconstruct(data, n_components, random_state):
    """
    Randomised truncated SVD reconstruction.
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
    Find the smallest number of components that explain at least
    ``variance_target`` of the variance (capped by ``max_components``).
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
    Rescale each gene so that its column sum matches the original raw
    column sum. The scaling factor is clipped to ``[1/clip, clip]``.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()
    scale = raw_gene_sum / (den_gene_sum + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    return data * scale


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink values ``0 < x < thresh`` with the mapping

        x → x² / (x + β)

    Zero entries stay zero. This operation pushes tiny positive values
    further toward zero, which is beneficial for the Poisson loss.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos = X > 0
    small = pos & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)
    out[small] = (X[small] * X[small]) / (X[small] + beta)
    out[pos & ~small] = X[pos & ~small]
    return out


def _anscombe_transform(X):
    """
    Variance‑stabilising Anscombe transform for Poisson data.
    Returns 2·sqrt(x + 3/8).
    """
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe(Y):
    """
    Inverse of the Anscombe transform:
        x ≈ (Y² / 4) - 3/8
    """
    return (Y * Y) / 4.0 - 3.0 / 8.0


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
    svd_weight=0.6,
    svd_variance_target=0.92,
    svd_components=None,
    use_svd=True,
    use_gene_diff=True,
    gene_knn=None,
    gene_t=1,
    gene_weight=0.1,
    gene_n_pca=None,
    beta_shrink=0.08,
    shrink_thresh=0.3,
    column_scale_clip=2.0,
    scale_columns=True,
    blend_alpha=0.05,
    transform="anscombe",  # {"anscombe", "sqrt"}
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser with reverse‑normalisation.
    The implementation follows the “reverse‑normalisation” pipeline
    (variance‑stabilising transform → library‑size normalisation → diffusion
    → inverse transform). Default parameters are tuned for a typical PBMC
    dataset.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw count matrix (dense or sparse).

    knn, t, n_pca, decay_factor, knn_max, random_state, n_jobs
        Cell‑graph construction / diffusion hyper‑parameters.

    n_hvg : int or None
        Number of highly‑variable genes for the cell‑graph.
        ``None`` → ``min(4000, 0.25·n_genes)``.

    hvg_method : {"disp", "var"}
        Gene‑selection strategy.  ``"disp"`` uses dispersion (default).

    min_gene_counts : int
        Genes with ≤ this total count are ignored when building the HVG set.

    svd_weight, svd_variance_target, svd_components, use_svd
        Low‑rank reconstruction parameters.

    use_gene_diff, gene_knn, gene_t, gene_weight, gene_n_pca
        Gene‑graph diffusion parameters.

    beta_shrink, shrink_thresh
        Conditional shrinkage of very small values (helps Poisson loss).

    column_scale_clip : float
        Maximal absolute multiplicative factor when restoring original
        gene‑wise library size.

    scale_columns : bool
        Whether to enforce raw gene totals after inverse transformation.

    blend_alpha : float ∈ [0,1]
        Blend the diffusion result with the raw library‑size‑normalised
        matrix (useful for very shallow diffusion).

    transform : {"anscombe", "sqrt"}
        Variance‑stabilising transform to apply before normalisation.
        ``"anscombe"`` (default) is generally superior for Poisson data.

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Setup
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑optimised)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))           # ≈1.5 % of cells
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(40, n_hvg)
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(15, int(0.015 * n_genes))
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Anscombe or simple sqrt)
    # ------------------------------------------------------------------
    if transform == "anscombe":
        X_trans = _anscombe_transform(X_arr)
    else:
        # classic sqrt with a small offset
        X_trans = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in transformed space*
    # ------------------------------------------------------------------
    # Rows are scaled to sum to 1. ``libsize`` holds the original per‑cell
    # total of the transformed counts.
    X_norm, libsize = scprep.normalize.library_size_normalize(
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
    # 5️⃣  HVG selection (only a subset of genes used for the graph)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs_sub = _select_hvg_dispersion(
            X_norm[:, keep_gene_mask], n_hvg=n_hvg, n_bins=20
        )
    else:  # variance‑ranking fallback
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
    diff_op = graph.diff_op  # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 7️⃣  Diffuse the *full* normalised matrix (geometric weighting)
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average(
        X_norm, diff_op, n_iter=t, decay_factor=decay_factor
    )

    # ------------------------------------------------------------------
    # 8️⃣  Row re‑normalisation (keeps each cell a probability vector)
    # ------------------------------------------------------------------
    data = _row_normalize(data)

    # ------------------------------------------------------------------
    # 9️⃣  Low‑rank reconstruction (optional)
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
    # 🔟  Gene‑graph diffusion (optional)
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
    # 1️⃣2️⃣  Ensure non‑negativity before inverse transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Inverse transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    # Bring the data back to the original transformed space
    data = data * libsize[:, None]

    if transform == "anscombe":
        # Inverse of the Anscombe transform
        data = _inverse_anscombe(data)
    else:
        # Simple square (inverse of sqrt(x+0.5) ≈ (x)**2 – 0.5, but the
        # constant 0.5 was only used to stabilise the forward transform.
        data = np.square(data)
        data -= 0.5
    # Clip any small negatives that may arise from the subtraction
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Aggressive shrinkage of tiny positive values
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
