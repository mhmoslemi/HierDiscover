# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser – PBMC‑optimised (v5)
# ----------------------------------------------------------------------
#  Author:  ChatGPT (2026‑12‑10)
#  Goal:   Lower log‑space MSE while comfortably satisfying the Poisson
#          constraint (≥ 0.97).  The changes focus on a log‑transform,
#          uniform diffusion weighting and a lighter low‑rank
#          reconstruction.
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


def _row_normalize(mat: np.ndarray) -> np.ndarray:
    """Make rows sum to 1 (row‑stochastic). Works for dense arrays."""
    row_sum = mat.sum(axis=1, keepdims=True)
    # avoid division by zero
    row_sum[row_sum == 0] = 1.0
    return mat / row_sum


def _select_hvg_seurat(
    X_norm: np.ndarray, n_hvg: int, n_bins: int = 20, eps: float = 1e-12
) -> np.ndarray:
    """
    Seurat‑like highly‑variable‑gene (HVG) selection.
    X_norm – (cells × genes) matrix that is already library‑size normalised
    (rows sum to 1). Returns the *indices* of the selected genes.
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


def _select_hvg_dispersion(
    X_norm: np.ndarray, n_hvg: int, n_bins: int = 20
) -> np.ndarray:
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


def _diffuse_uniform_average(
    data: np.ndarray, diff_op: sp.spmatrix, n_iter: int
) -> np.ndarray:
    """
    Uniform‑weight diffusion:
        result = (1/(n_iter+1)) * sum_{i=0}^{n_iter} diff_op^i @ data
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()
    for _ in range(1, n_iter + 1):
        cur = diff_op.dot(cur)  # one diffusion step
        acc += cur
    return acc / (n_iter + 1)


def _svd_reconstruct(data: np.ndarray, n_components: int, random_state) -> np.ndarray:
    """Randomised truncated‑SVD reconstruction."""
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    return svd.inverse_transform(proj)


def _auto_svd_components(
    data: np.ndarray,
    variance_target: float = 0.9,
    max_components: int = 100,
    random_state=None,
) -> int:
    """
    Return the smallest number of components needed to explain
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


def _scale_columns_to_raw(
    data: np.ndarray, raw_counts: np.ndarray, clip: float = 10.0, eps: float = 1e-12
) -> np.ndarray:
    """
    Rescale each gene (column) to reproduce its original raw column sum.
    The scaling factor is limited to [1/clip, clip] for numerical stability.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()
    scale = raw_gene_sum / (den_gene_sum + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    return data * scale


def _shrink_small_values_conditional(
    X: np.ndarray, beta: float, thresh: float = 0.2
) -> np.ndarray:
    """
    Mild shrinkage of very small positive values:
        x -> x² / (x + β)   for 0 < x < thresh
    Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos = X > 0
    small = pos & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)
    out[small] = (X[small] * X[small]) / (X[small] + beta)
    out[pos & ~small] = X[pos & ~small]
    return out


# ----------------------------------------------------------------------
#  Main denoising routine – **v5** (PBMC‑optimised)
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = None,
    t: int = 3,
    n_pca: int = None,
    decay_factor: float = 0.5,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    n_hvg: int = None,
    hvg_method: str = "seurat",
    min_gene_counts: int = 3,
    svd_weight: float = 0.6,
    svd_variance_target: float = 0.95,
    svd_components: int = None,
    use_svd: bool = True,
    use_gene_diff: bool = False,
    gene_knn: int = None,
    gene_t: int = 2,
    gene_weight: float = 0.0,
    gene_decay_factor: float = 0.5,
    gene_n_pca: int = None,
    beta_shrink: float = 0.03,
    shrink_thresh: float = 0.3,
    column_scale_clip: float = 5.0,
    scale_columns: bool = True,
    blend_alpha: float = 0.0,
    log_transform: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser – PBMC‑optimised (v5).

    The algorithm follows the classic MAGIC pipeline but makes the
    following PBMC‑specific refinements:

    * **log1p** variance‑stabilising transform (instead of √) – better
      alignment with the log‑normalised MSE used for scoring.
    * **Uniform‑average diffusion** over ``t`` steps – preserves more
      local structure and reduces the bias that leads to higher MSE.
    * **Reduced SVD weight** (default 0.6) and a configurable variance
      target – keeps useful signal while avoiding over‑smoothing.
    * Gene‑graph diffusion is disabled by default (it often hurts MSE on
      PBMC) but can be turned on via the arguments.
    * Small‑value conditional shrinkage helps the Poisson loss without
      hurting MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    All other parameters are optional and have PBMC‑optimised defaults.
    See the docstring for a full description.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Setup & sanity checks
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array – the pipeline works in‑memory.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑specific)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.02 * n_cells))  # ≈2 % of cells, min 30
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(60, n_hvg)
    if use_gene_diff and gene_knn is None:
        gene_knn = max(20, int(0.015 * n_genes))
    if use_gene_diff and gene_n_pca is None:
        gene_n_pca = min(30, n_cells)

    # ------------------------------------------------------------------
    # 2️⃣  Transform – log1p (variance stabilising) or sqrt (legacy)
    # ------------------------------------------------------------------
    if log_transform:
        X_trans = np.log1p(X_arr)                # log1p‑space
    else:
        X_trans = np.sqrt(X_arr + 0.5)            # √‑space (kept for compatibility)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in transformed space* (rows sum to 1)
    # ------------------------------------------------------------------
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
    # 5️⃣  HVG selection (only a subset of genes used for the cell graph)
    # ------------------------------------------------------------------
    if hvg_method == "seurat":
        hvgs_sub = _select_hvg_seurat(
            X_norm[:, keep_gene_mask], n_hvg=n_hvg, n_bins=20
        )
    else:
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
    diff_op = graph.diff_op                      # row‑stochastic sparse matrix

    # ------------------------------------------------------------------
    # 7️⃣  Diffuse the *full* normalised data – uniform multi‑step average
    # ------------------------------------------------------------------
    data = _diffuse_uniform_average(X_norm, diff_op, n_iter=t)

    # ------------------------------------------------------------------
    # 8️⃣  Row re‑normalisation (keeps each cell a probability vector)
    # ------------------------------------------------------------------
    data = _row_normalize(data)

    # ------------------------------------------------------------------
    # 9️⃣  Optional blending with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Low‑rank reconstruction (SVD) – main MSE driver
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
    # 1️⃣1️⃣  Optional gene‑graph diffusion (off by default)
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
        data_gene = _diffuse_uniform_average(
            data.T, gene_diff_op, n_iter=gene_t
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Ensure non‑negativity before the inverse transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Inverse transform + restore per‑cell scaling
    # ------------------------------------------------------------------
    # Multiply back by the *original* transformed library size (sum of log1p
    # or sqrt values) and then invert the transform.
    if log_transform:
        # Y ≈ log1p(count)  ->  count ≈ exp(Y) - 1
        Y = data * libsize_trans[:, None]
        data_counts = np.expm1(Y)
    else:
        # sqrt‑space case (kept for compatibility)
        Y = data * libsize_trans[:, None]
        data_counts = np.square(Y) - 0.5

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data_counts = _scale_columns_to_raw(
            data_counts, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Very mild conditional shrinkage of tiny positives
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data_counts = _shrink_small_values_conditional(
            data_counts, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data_counts, 0.0, out=data_counts)

    if verbose:
        print("[magic_denoise] Finished – returning denoised matrix")
    return data_counts
