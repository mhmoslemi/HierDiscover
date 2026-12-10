# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (reverse‑normalisation)
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from typing import Optional


# --------------------------------------------------------------
#  Helper functions (top‑level, no closures)
# --------------------------------------------------------------

def _select_hvg_dispersion(X_norm: np.ndarray,
                           n_hvg: int,
                           n_bins: int = 20) -> np.ndarray:
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion.
    Returns the column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        # Nothing to select – return all genes
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # raw dispersion (variance / mean)
    disp = gene_vars / (gene_means + eps)

    # bin genes by log10(mean) and compute a Z‑score within each bin
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # select top‑n_hvg genes (unsorted – faster)
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _lowrank_approximation(X: np.ndarray,
                           n_components: int,
                           random_state: Optional[int] = None) -> np.ndarray:
    """
    Truncated‑SVD low‑rank reconstruction.
    """
    if n_components <= 0:
        return X.copy()
    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm='randomized',
        n_iter=5,
    )
    low = svd.fit_transform(X)
    approx = svd.inverse_transform(low)
    return approx


def _shrink_small_values_conditional(X: np.ndarray,
                                     beta: float,
                                     thresh: float = 1.0) -> np.ndarray:
    """
    Soft‑shrink values 0 < x < thresh with the function
        x → x² / (x + β)
    Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[large_mask] = X[large_mask]

    return out


def _diffuse_weighted_average(data: np.ndarray,
                              diff_op: sp.spmatrix,
                              n_iter: int,
                              power: int = 2) -> np.ndarray:
    """
    Apply the diffusion operator `diff_op` repeatedly.
    The i‑th diffusion step receives a weight proportional to i**power
    (default quadratic, i.e. later steps dominate).  Returns the
    weighted average of the intermediate diffused states.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    weighted_sum = np.zeros_like(data)
    total_weight = 0.0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)          # one diffusion step
        w = float(i ** power)
        weighted_sum += w * cur
        total_weight += w

    return weighted_sum / total_weight


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    t: Optional[int] = None,
    n_pca: Optional[int] = None,
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    # low‑rank (SVD) hyper‑parameters
    lowrank_k: int = 30,
    # post‑processing
    blend_alpha: float = 0.85,
    beta_shrink: float = 0.03,
    shrink_thresh: float = 0.7,
    scale_columns: bool = True,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.5,
    verbose: bool = False,
    # legacy (kept for API compatibility)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style
    pipeline that respects the “reverse‑normalisation” order required for a
    low Poisson loss.

    Steps (high‑level)
        1️⃣  sqrt‑variance stabilisation (≈Anscombe)
        2️⃣  library‑size normalisation **in sqrt‑space**
        3️⃣  HVG selection
        4️⃣  build k‑NN graph on HVGs (PCA → distances)
        5️⃣  diffusion with quadratic‑time weighting
        6️⃣  low‑rank (truncated‑SVD) reconstruction
        7️⃣  gene‑wise variance weighting to merge diffusion & low‑rank
        8️⃣  optional blending with the original normalised matrix
        9️⃣  inverse sqrt‑transform (subtracting the constant)
        🔟  optional gene‑wise scaling to preserve original gene totals
        1️⃣1️⃣ small‑value shrinkage
        1️⃣2️⃣ enforce non‑negativity
    Returns a dense float matrix of the same shape as ``X``.
    """

    # ----------------------------------------------
    # 0️⃣  Basic checks, defaults, RNG
    # ----------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array (scprep gracefully handles sparse input)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # Dynamic defaults that work well for PBMC‑scale data
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    if t is None:
        t = 3                     # diffusion time (default in original MAGIC)
    if decay is None:
        decay = 0.5               # adaptive decay for the diffusion operator
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "lowrank_k:", lowrank_k)

    # ----------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like)
    # ----------------------------------------------
    #  sqrt(x + c)  –  c (sqrt_const) is a small offset that avoids a hard zero
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ----------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows → 1)
    # ----------------------------------------------
    #  rows sum to 1; keep the original sqrt‑library size for later back‑transform
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )  # libsize_sqrt is shape (n_cells,)

    # ----------------------------------------------
    # 3️⃣  HVG selection
    # ----------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] selected HVGs:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------
    # 4️⃣  Build cell–cell graph (fast PCA internally)
    # ----------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic transition matrix (sparse)

    # ----------------------------------------------
    # 5️⃣  Diffuse the **full** normalised √‑matrix (weighted averaging)
    # ----------------------------------------------
    diffused = _diffuse_weighted_average(X_norm, diff_op, t, power=2)

    # ----------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # ----------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm, n_components=lowrank_k, random_state=random_state
    )

    # ----------------------------------------------
    # 7️⃣  Gene‑wise variance weighting when mixing diffusion & low‑rank
    # ----------------------------------------------
    eps = 1e-12
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)
    weight_low = var_low / (var_low + var_diff + eps)        # (genes,)
    weight_low = weight_low[None, :]                         # broadcast to (1, genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # ----------------------------------------------
    # 8️⃣  Re‑normalise rows (required before inverse √‑transform)
    # ----------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # ----------------------------------------------
    # 9️⃣  Optional blending with the original normalised matrix
    # ----------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------
    # 🔟  Inverse √‑transform **with proper scaling**
    # ----------------------------------------------
    #  Undo the library‑size normalisation performed in sqrt‑space
    #  (multiply *before* squaring, then subtract the constant).
    #  This yields unbiased back‑transformed counts.
    sqrt_back = combined_norm * libsize_sqrt[:, None]        # still in sqrt‑space
    denoised = np.square(sqrt_back) - sqrt_const
    np.maximum(denoised, 0, out=denoised)                   # clip negatives

    # ----------------------------------------------
    # 1️⃣1️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ----------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)                     # original per‑gene totals
        den_gene_sum = denoised.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        scale_factors = np.clip(scale_factors,
                                1.0 / column_scale_clip,
                                column_scale_clip)
        denoised = denoised * scale_factors[None, :]

    # ----------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of very small positive values
    # ----------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised, beta=beta_shrink, thresh=shrink_thresh
        )

    # ----------------------------------------------
    # 1️⃣3️⃣  Numerical safety – enforce non‑negativity (again)
    # ----------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # ----------------------------------------------
    # 1️⃣4️⃣  Return dense array (same shape as input)
    # ----------------------------------------------
    return denoised
