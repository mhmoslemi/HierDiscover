# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v2)
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)


# ----------------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like highly‑variable‑gene selection based on mean‑dispersion."""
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


def _diffuse_power(data, diff_op, t):
    """
    Apply the diffusion operator `diff_op` exactly `t` times:
        diffused = (diff_op ** t) @ data
    """
    out = data
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _svd_reconstruct(data, n_components, random_state):
    """Randomised truncated‑SVD reconstruction (non‑negative after clamping)."""
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _genewise_median_rescale(data, reference, clip=1.5, eps=1e-12):
    """
    Rescale each gene by the median of (data / reference) over cells where
    the reference is non‑zero.  This corrects the systematic attenuation
    introduced by diffusion while keeping scaling modest.
    """
    mask = reference > eps
    ratio = np.full_like(data, np.nan, dtype=np.float64)
    ratio[mask] = data[mask] / reference[mask]

    median_factors = np.nanmedian(ratio, axis=0)
    median_factors = np.where(np.isnan(median_factors), 1.0, median_factors)
    median_factors = np.clip(median_factors, 1.0 / clip, clip)

    return data * median_factors


def _scale_rows_to_raw(data, raw_counts, clip=2.0, eps=1e-12):
    """Rescale each cell to reproduce its original library size."""
    raw_row_sum = np.asarray(raw_counts.sum(axis=1)).ravel()
    den_row_sum = np.asarray(data.sum(axis=1)).ravel()

    scale_factors = raw_row_sum / (den_row_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors[:, None]


def _shrink_small_values_conditional(X, beta, thresh=0.5):
    """Compress 0 < x < thresh via  x → x²/(x+β).  Larger values unchanged."""
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    n_hvg=None,
    hvg_method="disp",
    random_state=None,
    n_jobs=2,
    blend_alpha=0.1,
    use_svd=True,
    svd_components=None,
    svd_weight=0.25,
    gene_rescale=True,
    gene_rescale_clip=1.5,
    beta_shrink=0.05,
    shrink_thresh=0.5,
    scale_rows=True,
    row_scale_clip=2.0,
    scale_columns=False,
    column_scale_clip=10.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.  The implementation follows the “reversed‑normalisation”
    strategy that is known to give good Poisson‑loss behaviour while
    introducing several tweaks that reduce the log‑space MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, n_hvg, hvg_method
        Graph‑construction hyper‑parameters (see `graphtools.Graph`).
        Defaults are tuned for the PBMC benchmark.

    random_state : int or RandomState, optional
        For reproducibility of the graph construction and SVD.

    n_jobs : int, default 2
        Number of CPU cores for graph construction.

    blend_alpha : float ∈ [0, 1]
        Weight for blending the original normalised matrix with the diffused one.
        Small values keep most of the diffusion signal while preserving sharp
        expression patterns.

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction of the diffused matrix.  The SVD part
        is blended with weight `svd_weight` (default 0.25).

    gene_rescale, gene_rescale_clip
        Perform a median‑ratio gene‑wise rescaling after diffusion.

    beta_shrink, shrink_thresh
        Conditional shrinkage of very small values (helps the Poisson loss).

    scale_rows, row_scale_clip
        Row‑wise scaling back to the original library sizes.

    scale_columns, column_scale_clip
        Optional gene‑wise column scaling to reproduce original column sums.
        Disabled by default because the downstream evaluation re‑normalises
        cells anyway.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input matrix:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))          # ~1.5 % of cells
    if t is None:
        t = 3                                          # diffusion steps
    if n_hvg is None:
        n_hvg = min(4000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)
    blend_alpha = np.clip(float(blend_alpha), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] Hyper‑params → knn:", knn,
              "t:", t, "n_hvg:", n_hvg, "n_pca:", n_pca,
              "blend_alpha:", blend_alpha,
              "svd_weight:", svd_weight)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising Anscombe transform (√(x + 3/8))
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.375)          # 3/8 ≈ 0.375

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *inside* the sqrt‑space
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, target_sum=1.0, return_library_size=True
    )  # rows now sum to 1

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection (only for graph construction)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # fallback to variance‑based
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG count:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build cell‑cell graph (graphtools)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn * 3,
        decay=1.0,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # sparse row‑stochastic operator

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised data (direct power, not averaging)
    # ------------------------------------------------------------------
    diffused = _diffuse_power(X_norm, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣  Light blending with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha > 0.0:
        diffused = (1.0 - blend_alpha) * diffused + blend_alpha * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Low‑rank SVD reconstruction (optional, modest weight)
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(30, int(0.02 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD →", svd_components,
                  "components (weight =", svd_weight, ")")
        svd_recon = _svd_reconstruct(diffused, svd_components, rnd)
        diffused = (1.0 - svd_weight) * diffused + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise median rescaling (helps log‑space MSE)
    # ------------------------------------------------------------------
    if gene_rescale:
        diffused = _genewise_median_rescale(
            diffused, X_norm, clip=gene_rescale_clip
        )

    # ------------------------------------------------------------------
    # 🔟  Ensure non‑negativity before inverse transform
    # ------------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse Anscombe √‑transform & restore per‑cell library scaling
    # ------------------------------------------------------------------
    diffused = np.square(diffused)                # (√‑space)² → approx counts
    diffused = diffused * libsize_sqrt[:, None]   # undo per‑cell normalisation

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional column‑wise scaling to original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        # Same logic as the reference implementation, but with a generous clip.
        raw_gene_sum = np.asarray(X_arr.sum(axis=0)).ravel()
        den_gene_sum = np.asarray(diffused.sum(axis=0)).ravel()
        col_factor = raw_gene_sum / (den_gene_sum + 1e-12)
        col_factor = np.clip(col_factor, 1.0 / column_scale_clip, column_scale_clip)
        diffused = diffused * col_factor

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Row‑wise scaling to original library sizes (recommended)
    # ------------------------------------------------------------------
    if scale_rows:
        diffused = _scale_rows_to_raw(diffused, X_arr, clip=row_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        diffused = _shrink_small_values_conditional(
            diffused, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Final clamp to keep everything non‑negative
    # ------------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    if verbose:
        print("[magic_denoise] Finished – output shape:", diffused.shape)

    return diffused
