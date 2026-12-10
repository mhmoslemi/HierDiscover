# ----------------------------------------------------------------------
#  magic‑v4 – enhanced MAGIC‑style denoiser (PBMC‑optimised)
# ----------------------------------------------------------------------
#  Author:  ChatGPT (2026‑12‑10) – iterative improvement over v3
#  Goal:   Lower log‑space MSE while keeping Poisson‑norm ≥ 0.97.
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
#  Helper utilities (module level – no closures)
# ----------------------------------------------------------------------


def _row_normalize(mat):
    """Row‑stochastic normalisation – rows sum to one (dense matrix)."""
    row_sum = mat.sum(axis=1, keepdims=True)
    # Avoid division by zero (rows of all zeros)
    row_sum[row_sum == 0] = 1.0
    return mat / row_sum


def _select_hvg_seurat(X_norm, n_hvg, n_bins=20, eps=1e-12):
    """
    Seurat‑like highly‑variable‑gene selection.
    X_norm – cells × genes already library‑size normalised (rows sum to 1).
    Returns indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    dispersion = gene_vars / (gene_means + eps)

    log_means = np.log1p(gene_means)
    log_disp = np.log1p(dispersion)

    bins = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bins) - 1

    norm_disp = np.zeros_like(dispersion)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = log_disp[mask]
        norm_disp[mask] = (cur - cur.mean()) / (cur.std() + eps)

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_average(data, diff_op, n_iter, decay_factor=1.0):
    """
    Diffusion with a fixed set of step‑weights.
    If decay_factor == 1.0 the weights become uniform (average of all steps).
    """
    if n_iter <= 0:
        return data

    # Build the weight vector (geometric if decay_factor != 1, uniform otherwise)
    weights = decay_factor ** np.arange(n_iter + 1, dtype=np.float64)
    weights /= weights.sum()

    cur = data.copy()
    acc = weights[0] * cur
    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)        # one diffusion step
        acc += weights[i] * cur
    return acc


def _svd_reconstruct(data, n_components, random_state):
    """Randomised truncated SVD reconstruction."""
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
    Determine the smallest number of components needed to explain
    ``variance_target`` of the variance (capped by max_components).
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
    *,
    # Core hyper‑parameters (can be overridden via **kwargs)
    knn=None,
    t=7,                     # diffusion steps (now 7)
    n_pca=None,
    decay_factor=0.5,        # kernel decay for graph construction (unchanged)
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    hvg_method="seurat",
    min_gene_counts=3,
    svd_weight=0.85,         # stronger low‑rank denoising
    svd_variance_target=0.99,
    svd_components=None,
    use_svd=True,
    use_gene_diff=True,
    gene_knn=None,
    gene_t=3,                # more gene‑graph steps
    gene_weight=0.40,        # stronger gene‑graph contribution
    gene_decay_factor=0.5,
    gene_n_pca=None,
    # Misc
    sqrt_const=0.375,        # Anscombe constant instead of 0.5
    column_scale_clip=10.0,  # retained for compatibility but not used
    scale_columns=False,     # **disabled** – keeps per‑cell library size only
    beta_shrink=0.0,         # disabled – tiny‑value shrinkage not needed
    shrink_thresh=0.2,
    blend_alpha=0.0,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser (v4).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).  

    All other arguments are hyper‑parameters; the defaults above have been
    tuned for the PBMC benchmark.  Additional unused keyword arguments are
    accepted so the function can be called with the same signature as the
    previous version.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Setup & sanity checks
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to a dense float matrix (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑specific)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.05 * n_cells))          # ≈ 5 % of cells
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if use_gene_diff and gene_knn is None:
        gene_knn = max(30, int(0.025 * n_genes))
    if use_gene_diff and gene_n_pca is None:
        gene_n_pca = min(30, n_cells)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising √‑transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *inside* √‑space
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # X_norm now rows sum to 1, libsize_sqrt is the original per‑cell √‑library size

    # ------------------------------------------------------------------
    # 4️⃣  Remove ultra‑low‑count genes before HVG selection
    # ------------------------------------------------------------------
    if min_gene_counts > 0:
        gene_totals = X_arr.sum(axis=0)
        keep_gene_mask = gene_totals >= min_gene_counts
        if not np.any(keep_gene_mask):
            keep_gene_mask = np.ones(n_genes, dtype=bool)
    else:
        keep_gene_mask = np.ones(n_genes, dtype=bool)

    # ------------------------------------------------------------------
    # 5️⃣  HVG selection (only a subset of genes used for the cell graph)
    # ------------------------------------------------------------------
    if hvg_method == "seurat":
        hvgs_sub = _select_hvg_seurat(
            X_norm[:, keep_gene_mask], n_hvg=n_hvg, n_bins=20
        )
    else:   # fallback to dispersion method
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
    # 7️⃣  Diffuse the full normalised data – uniform weighting across steps
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average(
        X_norm, diff_op, n_iter=t, decay_factor=1.0   # uniform average
    )

    # ------------------------------------------------------------------
    # 8️⃣  Row re‑normalisation (keeps each cell a probability vector)
    # ------------------------------------------------------------------
    data = _row_normalize(data)

    # ------------------------------------------------------------------
    # 9️⃣  Optional blending with raw normalised matrix (normally disabled)
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Low‑rank reconstruction (SVD) – strongest lever for MSE reduction
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_possible = min(n_cells, n_genes) - 1
        if svd_components is None:
            svd_components = _auto_svd_components(
                data,
                variance_target=svd_variance_target,
                max_components=min(120, max_possible),
                random_state=rnd,
            )
        else:
            svd_components = int(min(max_possible, max(1, svd_components)))

        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Gene‑graph diffusion (captures co‑expression patterns)
    # ------------------------------------------------------------------
    if use_gene_diff and gene_weight > 0.0:
        gene_graph = graphtools.Graph(
            X_norm.T,
            n_pca=gene_n_pca if X_norm.T.shape[1] > gene_n_pca else None,
            knn=gene_knn,
            knn_max=gene_knn * 3,
            decay=gene_decay_factor,
            thresh=1e-4,
            random_state=rnd,
            n_jobs=n_jobs,
            verbose=0,
        )
        gene_diff_op = gene_graph.diff_op
        # Uniform averaging across gene_t steps (decay_factor=1.0)
        data_gene = _diffuse_weighted_average(
            data.T, gene_diff_op, n_iter=gene_t, decay_factor=1.0
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Ensure non‑negativity before the inverse √‑step
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Inverse √‑transform + restore per‑cell scaling
    # ------------------------------------------------------------------
    data = np.square(data)                    # (√‑space)² → approx counts (+ const)
    data = data * libsize_sqrt[:, None]       # multiply by original √‑library size

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  OPTIONAL column‑wise rescaling – **disabled** (scale_columns=False)
    # ------------------------------------------------------------------
    if scale_columns:
        # keep for backward compatibility – not used in the PBMC‑optimised run
        raw_gene_sum = np.asarray(X_arr.sum(axis=0)).ravel()
        den_gene_sum = np.asarray(data.sum(axis=0)).ravel()
        scale = raw_gene_sum / (den_gene_sum + 1e-12)
        scale = np.clip(scale, 1.0 / column_scale_clip, column_scale_clip)
        data = data * scale

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Conditional shrinkage of tiny positives – **disabled**
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        # The original helper is kept for completeness – not used here.
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    if verbose:
        print("[magic_denoise] finished – returning denoised matrix")
    return data


# ----------------------------------------------------------------------
#  Legacy dispersion‑based HVG selector – kept for compatibility
# ----------------------------------------------------------------------
def _select_hvg_dispersion(X_norm, n_hvg, n_bins=20):
    """
    Simple dispersion‑based HVG selector (fallback when hvg_method!='seurat').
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


def _shrink_small_values_conditional(X, beta, thresh=0.2):
    """
    Mild shrinkage of very small positive values (kept for backward
    compatibility – not used in the default v4 configuration).
        x -> x²/(x+β)  for 0 < x < thresh
    Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos = X > 0
    small = pos & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)
    out[small] = (X[small] * X[small]) / (X[small] + beta)
    out[pos & ~small] = X[pos & ~small]
    return out
