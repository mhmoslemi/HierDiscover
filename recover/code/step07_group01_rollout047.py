# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark – v5)
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from typing import Optional


# --------------------------------------------------------------
#  Helper functions
# --------------------------------------------------------------

def _select_hvg_dispersion(X_norm: np.ndarray,
                           n_hvg: int,
                           n_bins: int = 20) -> np.ndarray:
    """
    Seurat‑like highly Variable Gene (HVG) selection based on mean‑dispersion.
    Returns column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # raw dispersion
    disp = gene_vars / (gene_means + eps)

    # bin by log‑mean
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(),
                            log_means.max(),
                            n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

    # z‑score within each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        norm_disp[mask] = (cur - cur.mean()) / (cur.std() + eps)

    # keep top n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted(data: np.ndarray,
                      diff_op: sp.spmatrix,
                      max_iter: int,
                      weight_scheme: str = "uniform",
                      decay: float = 0.5) -> np.ndarray:
    """
    Perform diffusion for ``max_iter`` steps and return a weighted average
    of the intermediate states.

    Supported ``weight_scheme`` values:
        * ``uniform`` – all steps equally weighted (original MAGIC)
        * ``linear``  – weight ∝ step index
        * ``exp``     – exponential weighting, newer steps get weight
                        ``decay**(max_iter - i)``.
    """
    if max_iter <= 0:
        return data.copy()

    cur = data.copy()
    acc = np.zeros_like(data, dtype=np.float64)
    total_w = 0.0

    for i in range(1, max_iter + 1):
        # one diffusion step (row‑stochastic operator)
        cur = diff_op.dot(cur)

        if weight_scheme == "uniform":
            w = 1.0
        elif weight_scheme == "linear":
            w = float(i)
        elif weight_scheme == "exp":
            w = decay ** (max_iter - i)
        else:
            w = 1.0

        acc += w * cur
        total_w += w

    # normalise by total weight
    return acc / max(total_w, 1e-12)


def _shrink_small_values_conditional(X: np.ndarray,
                                     beta: float,
                                     thresh: float = 1.0) -> np.ndarray:
    """
    For ``0 < x < thresh`` apply the map ``x → x²/(x + β)``.
    Zero entries stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger values unchanged
    out[large_mask] = X[large_mask]

    return out


def _lowrank_approximation(X: np.ndarray,
                           n_components: int,
                           random_state: Optional[int] = None):
    """
    Low‑rank (Truncated SVD) reconstruction of ``X``.
    Returns the reconstructed matrix and the sum of explained‑variance ratios.
    """
    if n_components <= 0:
        return X.copy(), 0.0

    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
        n_iter=5,
    )
    low = svd.fit_transform(X)
    approx = svd.inverse_transform(low)

    # explained variance ratio (proxy for fraction of variance captured)
    var_ratio_sum = float(np.sum(svd.explained_variance_ratio_)) \
        if hasattr(svd, "explained_variance_ratio_") else 0.0

    # clip negatives – diffusion and SVD should be non‑negative
    approx = np.maximum(approx, 0.0)

    return approx, var_ratio_sum


# --------------------------------------------------------------
#  Main denoising routine – v5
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
    lowrank_k: int = 200,
    lowrank_weight: Optional[float] = None,   # if None → dynamic based on variance
    diffusion_weight: Optional[float] = None, # if None computed from lowrank_weight
    # diffusion weighting scheme
    weight_scheme: str = "exp",                # "uniform", "linear", "exp"
    diffusion_decay_weight: float = 0.7,       # used only when weight_scheme == "exp"
    # post‑processing
    blend_alpha: float = 0.75,
    beta_shrink: float = 0.05,
    shrink_thresh: float = 1.0,
    scale_columns: bool = True,
    column_scale_clip: float = 1.5,
    sqrt_const: float = 0.375,                 # 3/8 – Anscombe stabiliser
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion + low‑rank reconstruction pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw count matrix (dense or sparse).
    knn, t, n_pca, decay, knn_max : int / float, optional
        Graph construction / diffusion hyper‑parameters.
    n_hvg : int, optional
        Number of highly‑variable genes to retain for graph building.
    lowrank_k : int, optional
        Number of SVD components for the low‑rank approximation.
    blend_alpha : float ∈ [0,1]
        Weight of the combined diffusion/low‑rank signal when blended with
        the original normalised matrix.
    beta_shrink, shrink_thresh : float, optional
        Parameters for conditional shrinking of very small positive values.
    scale_columns : bool, optional
        Whether to renormalise gene totals to match the original library.
    column_scale_clip : float, optional
        Maximum absolute scaling factor applied to any gene.
    sqrt_const : float, optional
        Constant added before the square‑root transform (Anscombe).
    random_state : int, optional
        Seed for reproducibility.
    verbose : bool, optional
        If True, prints a short progress report.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (non‑negative, same shape as input).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks, RNG, dense conversion
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = np.asarray(X, dtype=np.float64, order="C")  # dense view
    if sp.issparse(X_arr):
        X_arr = X_arr.toarray()
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)                     # shape (n_cells,)
    # avoid division by zero
    libsize_sqrt_safe = np.where(libsize_sqrt > 0,
                                 libsize_sqrt,
                                 1e-12)
    X_norm = X_sqrt / libsize_sqrt_safe[:, None]         # rows sum to 1

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection on the normalised √‑matrix
    # ------------------------------------------------------------------
    if n_hvg is None:
        n_hvg = min(5000, int(0.30 * n_genes))
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # simple variance‑ranking fallback
        if n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (fast PCA internally)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.02 * n_cells))
    if knn_max is None:
        knn_max = knn * 4
    if n_pca is None:
        n_pca = min(50, hvgs.size)

    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay if decay is not None else 0.7,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # sparse row‑stochastic matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised √‑matrix with weighting
    # ------------------------------------------------------------------
    if t is None:
        t = 4
    diffused = _diffuse_weighted(
        X_norm,
        diff_op,
        max_iter=t,
        weight_scheme=weight_scheme,
        decay=diffusion_decay_weight,
    ) if t > 0 else X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation and explained variance
    # ------------------------------------------------------------------
    lowrank, var_ratio = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Determine component weights (dynamic but bounded)
    # ------------------------------------------------------------------
    if lowrank_weight is None:
        # Use a modestly boosted proportion of the low‑rank part
        lowrank_weight = min(var_ratio * 1.2, 0.9)
    else:
        lowrank_weight = float(lowrank_weight)

    if diffusion_weight is None:
        diffusion_weight = 1.0 - lowrank_weight
    else:
        diffusion_weight = float(diffusion_weight)

    total_w = lowrank_weight + diffusion_weight
    if total_w == 0:
        lowrank_weight = diffusion_weight = 0.0
    else:
        lowrank_weight /= total_w
        diffusion_weight /= total_w

    if verbose:
        print("[magic_denoise] component weights – lowrank:",
              f"{lowrank_weight:.3f}, diffusion: {diffusion_weight:.3f}")

    # ------------------------------------------------------------------
    # 8️⃣  Combine diffusion and low‑rank components
    # ------------------------------------------------------------------
    combined = diffusion_weight * diffused + lowrank_weight * lowrank

    # ------------------------------------------------------------------
    # 9️⃣  Row‑normalise again (required before inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 🔟   Optional blending with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    # (√‑space)² → approximate raw counts, then rebalance to original library size
    denoised = np.square(combined_norm) * libsize_sqrt[:, None]

    # Enforce that each cell retains its original total count
    original_libsize = X_arr.sum(axis=1)                     # shape (n_cells,)
    current_libsize = denoised.sum(axis=1)                   # shape (n_cells,)
    scale_factors_cells = original_libsize / np.maximum(
        current_libsize, 1e-12
    )
    denoised = denoised * scale_factors_cells[:, None]

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)          # original totals per gene
        den_gene_sum = denoised.sum(axis=0)       # after cell‑wise scaling
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        # Clip extreme amplification / attenuation
        clip_val = max(column_scale_clip, 1e-12)
        scale_factors = np.clip(
            scale_factors,
            1.0 / clip_val,
            clip_val,
        )
        denoised = denoised * scale_factors   # broadcasting over rows

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – denoised matrix shape",
              denoised.shape)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Return dense array (same shape as input)
    # ------------------------------------------------------------------
    return denoised
