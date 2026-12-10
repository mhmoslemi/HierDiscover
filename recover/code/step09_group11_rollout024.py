# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser – PBMC‑optimised (v3)
# ----------------------------------------------------------------------
#  Author:  ChatGPT (2026‑12‑10)
#  Goal:   Lower log‑space MSE while respecting the Poisson constraint.
#  Improvements over v2:
#           • Correct inverse‑sqrt ordering (multiply by libsize_sqrt
#             before squaring, subtract the 0.5 offset).
#           • More aggressive diffusion (t = 5, decay = 0.5).
#           • Optimal hard‑threshold SVD (Gavish‑Donoho) for low‑rank
#             reconstruction.
#           • Tighter column‑scale clipping (clip = 2.0).
#           • Minor tweaks to defaults (gene‑diff weight, blend_alpha).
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
#  Helper utilities – kept at top level (no closures)
# ----------------------------------------------------------------------


def _row_normalize(mat):
    """Row‑stochastic normalisation (rows sum to 1). Works for dense matrices."""
    row_sum = mat.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return mat / row_sum


def _select_hvg_dispersion(X_norm, n_hvg, n_bins=20):
    """Seurat‑like HVG selection on a library‑size‑normalised matrix."""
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
        w_i = decay_factor**i, i = 0 … n_iter,
    normalised to sum to 1.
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
    """Randomised truncated SVD followed by reconstruction."""
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    return svd.inverse_transform(proj)


def _auto_svd_components(data, variance_target=0.9, max_components=100,
                         random_state=None):
    """Return smallest number of components that explain at least
    ``variance_target`` of variance (capped by ``max_components``)."""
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


def _optimal_svd_threshold(singular_vals, m, n):
    """
    Gavish–Donoho optimal hard‑threshold for singular values under
    i.i.d. Gaussian noise.
    Returns the threshold τ; components with singular values ≤ τ are discarded.
    """
    beta = m / n if n >= m else n / m
    # The optimal asymptotic threshold for the standard Marchenko–Pastur
    # distribution (see Gavish & Donoho, 2014)
    # τ = ω(β) * median(singular_vals)
    # where ω(β) ≈ ( (β**0.5 + 1) * (β**0.5 + 1) )**0.5
    # For simplicity we use the closed‑form approximation from the paper.
    # The exact value of ω is:
    #   ω = ( ( ( (beta**0.5 + 1) * (beta**0.5 + 1) ) * (beta**0.5 + 1) ) ** (1/3) ) /
    #       ( ( (beta**0.5 + 1) ) ** (2/3) )
    # The authors provide a simple lookup table; we adopt the widely used
    # approximation 0.56 * (beta**0.5 + 1) .
    omega = 0.56 * (beta**0.5 + 1.0)
    median_sv = np.median(singular_vals)
    return omega * median_sv


def _scale_columns_to_raw(data, raw_counts, clip=2.0, eps=1e-12):
    """
    Rescale each gene to reproduce its original raw column sum.
    Scaling factor is limited to [1/clip, clip] for numerical stability.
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
    Zeros stay zero.  This pushes tiny positive values toward zero,
    which is beneficial for the Poisson loss.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos = X > 0
    small = pos & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)
    out[small] = (X[small] * X[small]) / (X[small] + beta)
    out[pos & ~small] = X[pos & ~small]
    return out


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn=None,
    t=5,
    n_pca=None,
    decay_factor=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    hvg_method="disp",
    min_gene_counts=3,
    svd_weight=0.6,
    svd_variance_target=0.95,
    svd_components=None,
    use_svd=True,
    use_optimal_svd=False,
    use_gene_diff=True,
    gene_knn=None,
    gene_t=1,
    gene_weight=0.1,
    gene_n_pca=None,
    beta_shrink=0.06,
    shrink_thresh=0.5,
    column_scale_clip=2.0,
    scale_columns=True,
    blend_alpha=0.05,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser – reverse‑normalisation pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw count matrix (dense or sparse).

    knn, t, n_pca, decay_factor, knn_max, random_state, n_jobs
        Cell‑graph construction / diffusion hyper‑parameters.
        Defaults are tuned for a typical PBMC dataset.

    n_hvg : int or None
        Number of highly‑variable genes for the cell‑graph.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        Gene‑selection strategy.  ``"disp"`` uses the dispersion method
        (default).

    min_gene_counts : int
        Genes with ≤ this total count are ignored when building the HVG set.

    svd_weight, svd_variance_target, svd_components, use_svd
        Low‑rank reconstruction parameters.

    use_optimal_svd : bool
        If True, compute an optimal hard‑threshold and keep only components
        above it (overrides ``svd_components``).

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

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))          # ≈1.5 % of cells, min 15
    if knn_max is None:
        knn_max = knn * 3
    if n_pca is None:
        n_pca = min(50, n_hvg if n_hvg is not None else 30)
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(15, int(0.015 * n_genes))
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe‑like)
    # ------------------------------------------------------------------
    # Adding 0.5 mimics the classical Anscombe transform and reduces bias
    # for zeros.
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in sqrt‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )   # libsize_sqrt = Σ_j sqrt(x_ij + 0.5)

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
    # 9️⃣  Low‑rank reconstruction (optional) – hard‑threshold SVD or blend
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_possible = min(n_cells, n_genes) - 1
        if use_optimal_svd:
            # Compute full SVD (exponential cost) only on a down‑sampled
            # version if the matrix is huge – here we rely on TruncatedSVD
            # with a generous component count and then apply the optimal
            # threshold to the singular values.
            approx_components = min(100, max_possible)
            svd = TruncatedSVD(
                n_components=approx_components,
                algorithm="randomized",
                random_state=rnd,
            )
            proj = svd.fit_transform(data)
            S = svd.singular_values_
            tau = _optimal_svd_threshold(S, n_cells, n_genes)
            keep = S > tau
            if np.sum(keep) == 0:   # fall back to variance_target heuristic
                svd_components = _auto_svd_components(
                    data, variance_target=svd_variance_target,
                    max_components=approx_components,
                    random_state=rnd,
                )
                svd_recon = _svd_reconstruct(data, svd_components, rnd)
            else:
                # Reconstruct using only kept components
                U = svd.components_.T[:, keep]   # shape (genes, k)
                V = proj[:, keep]                 # shape (cells, k)
                svd_recon = (V @ (U.T * S[keep])).astype(np.float64)
        else:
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

        # Blend low‑rank reconstruction with diffused data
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
    # 1️⃣2️⃣  Re‑normalise rows (the blend may have broken stochasticity)
    # ------------------------------------------------------------------
    data = _row_normalize(data)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Correct inverse sqrt transform (multiply by libsize_sqrt first)
    # ------------------------------------------------------------------
    # At this point each row is a probability vector in sqrt‑space.
    # Rescale by the original √‑library size, then square and subtract the
    # constant added before the forward sqrt.
    data = data * libsize_sqrt[:, None]          # back to √‑counts
    np.maximum(data, 0.0, out=data)              # safety
    data = np.square(data) - 0.5                 # undo sqrt(x+0.5)
    data[data < 0] = 0.0                         # clip possible negatives

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Column‑wise rescaling to preserve original gene totals (optional)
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
