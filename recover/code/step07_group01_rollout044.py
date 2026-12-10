# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark – v5)
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from typing import Optional, Tuple


# --------------------------------------------------------------
#  Helper functions
# --------------------------------------------------------------

def _select_hvg_dispersion(X_norm: np.ndarray,
                           n_hvg: int,
                           n_bins: int = 20) -> np.ndarray:
    """
    Seurat‑like HVG selection based on mean‑dispersion.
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
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1   # 0‑based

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
                      weight_scheme: str = 'uniform',
                      decay: float = 0.5) -> np.ndarray:
    """
    Diffuse `data` for `max_iter` steps, returning a weighted average of
    the intermediate states.
    Supported `weight_scheme`:
        - 'uniform' : equal weight (standard MAGIC)
        - 'linear'  : later steps get linearly higher weight
        - 'exp'     : exponential weighting, newer steps get weight `decay**(max-i)`
    """
    if max_iter <= 0:
        return data.copy()

    cur = data.copy()
    acc = np.zeros_like(data, dtype=np.float64)
    total_w = 0.0

    for i in range(1, max_iter + 1):
        cur = diff_op.dot(cur)      # one diffusion step
        if weight_scheme == 'uniform':
            w = 1.0
        elif weight_scheme == 'linear':
            w = float(i)
        elif weight_scheme == 'exp':
            w = decay ** (max_iter - i)
        else:
            w = 1.0
        acc += w * cur
        total_w += w

    return acc / max(total_w, 1e-12)


def _shrink_small_values_conditional(X: np.ndarray,
                                     beta: float,
                                     thresh: float = 1.0) -> np.ndarray:
    """
    For 0 < x < thresh apply x → x²/(x+β); zeros stay zero.
    This pushes very small positive values toward zero (helpful for Poisson loss).
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[large_mask] = X[large_mask]

    return out


def _lowrank_approximation(X: np.ndarray,
                           n_components: int,
                           random_state: Optional[int] = None) -> Tuple[np.ndarray, float]:
    """
    Low‑rank (Truncated‑SVD) reconstruction of `X`.
    Returns the reconstructed matrix and the sum of explained variance ratios.
    """
    if n_components <= 0:
        return X.copy(), 0.0

    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm='randomized',
        n_iter=5,
    )
    low = svd.fit_transform(X)
    approx = svd.inverse_transform(low)

    if hasattr(svd, 'explained_variance_ratio_'):
        var_ratio_sum = float(np.sum(svd.explained_variance_ratio_))
    else:
        var_ratio_sum = 0.0

    approx = np.maximum(approx, 0.0)   # enforce non‑negativity
    return approx, var_ratio_sum


def _anscombe_transform(X: np.ndarray,
                        const: float = 3.0/8.0,
                        factor: float = 2.0) -> np.ndarray:
    """Anscombe VST: y = factor * sqrt(x + const)"""
    return factor * np.sqrt(X + const)


def _inverse_anscombe_transform(Y: np.ndarray,
                                const: float = 3.0/8.0,
                                factor: float = 2.0) -> np.ndarray:
    """Inverse of the Anscombe VST: x̂ = (y/factor)² – const"""
    Y = np.maximum(Y, 0.0)
    return (Y / factor) ** 2 - const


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
    n_jobs: int = 2,
    # reproducibility
    random_state: Optional[int] = None,
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    # low‑rank (SVD) hyper‑parameters
    lowrank_k: int = 150,
    lowrank_weight: Optional[float] = None,
    diffusion_weight: Optional[float] = None,
    # diffusion step weighting
    t_weight: str = "exp",                # "uniform", "linear", "exp"
    diffusion_decay_weight: float = 0.7,  # used only when t_weight == "exp"
    # post‑processing
    blend_alpha: float = 0.9,
    beta_shrink: float = 0.02,
    shrink_thresh: float = 0.5,
    scale_columns: bool = True,
    column_scale_clip: float = 3.0,
    # Anscombe VST parameters
    anscombe_const: float = 3.0/8.0,
    anscombe_factor: float = 2.0,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style
    pipeline.  The defaults are tuned for the PBMC benchmark and aim
    to reduce MSE while comfortably satisfying the Poisson constraint.
    All arguments are optional and can be overridden via ``kwargs``.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks, RNG, and defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense numpy array (float64) – the PBMC data fits in memory
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------- hyper‑parameter defaults -------------------
    if knn is None:
        knn = max(10, int(0.015 * n_cells))          # a bit larger neigh.
    if t is None:
        t = 4                                          # more smoothing
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(60, n_hvg)                        # reasonable PCA dim

    # Allow arbitrary extra kwargs to silently override any of the above
    for key, val in kwargs.items():
        if key in locals():
            locals()[key] = val   # noqa: PYL-W0122

    if verbose:
        print("[magic_denoise] params:",
              f"knn={knn}, t={t}, n_pca={n_pca}, lowrank_k={lowrank_k}")

    # --------------------------------------------------------------
    # 1️⃣  Anscombe variance‑stabilising transform
    # --------------------------------------------------------------
    X_vst = _anscombe_transform(X_arr,
                                 const=anscombe_const,
                                 factor=anscombe_factor)

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the VST space* (rows sum to 1)
    # --------------------------------------------------------------
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst,
        rescale=1.0,
        return_library_size=True,
    )   # X_norm rows sum to 1, libsize_vst = row sums of X_vst

    # --------------------------------------------------------------
    # 3️⃣  HVG selection on the normalised VST matrix
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (PCA is performed internally)
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised VST matrix with weighting
    # --------------------------------------------------------------
    diffused = _diffuse_weighted(
        X_norm,
        diff_op,
        max_iter=t,
        weight_scheme=t_weight,
        decay=diffusion_decay_weight,
    ) if t > 0 else X_norm.copy()

    # --------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation of the normalised VST matrix
    # --------------------------------------------------------------
    lowrank, var_ratio = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # --------------------------------------------------------------
    # 7️⃣  Determine component weights (dynamic, but diffusion dominates)
    # --------------------------------------------------------------
    if lowrank_weight is None:
        # Give low‑rank a modest ceiling (diffusion stays dominant)
        lowrank_weight = min(0.3, var_ratio * 1.2)
    else:
        lowrank_weight = float(lowrank_weight)

    if diffusion_weight is None:
        diffusion_weight = 1.0 - lowrank_weight
    else:
        diffusion_weight = float(diffusion_weight)

    # Normalise to a proper convex combination
    total_w = lowrank_weight + diffusion_weight
    if total_w > 0:
        lowrank_weight /= total_w
        diffusion_weight /= total_w
    else:
        lowrank_weight = diffusion_weight = 0.0

    if verbose:
        print("[magic_denoise] component weights – lowrank:",
              f"{lowrank_weight:.3f}, diffusion: {diffusion_weight:.3f}")

    # --------------------------------------------------------------
    # 8️⃣  Combine diffusion and low‑rank components
    # --------------------------------------------------------------
    combined = diffusion_weight * diffused + lowrank_weight * lowrank

    # --------------------------------------------------------------
    # 9️⃣  Row‑normalise again (required before inverse VST)
    # --------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # --------------------------------------------------------------
    # 🔟   Optional blending with the original normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Inverse VST and restore per‑cell library scaling (raw counts)
    # --------------------------------------------------------------
    # Multiply back the original VST library size (rows sum to 1 → * libsize_vst)
    T_hat = combined_norm * libsize_vst[:, None]        # still in VST space

    # Invert the Anscombe transform
    denoised = _inverse_anscombe_transform(
        T_hat,
        const=anscombe_const,
        factor=anscombe_factor,
    )
    np.maximum(denoised, 0, out=denoised)               # safety

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Rescale each cell to its original total UMI count
    # --------------------------------------------------------------
    raw_libsize = X_arr.sum(axis=1, keepdims=False)    # original library sizes
    denoised_libsize = denoised.sum(axis=1, keepdims=False)
    eps = 1e-12
    cell_scale = raw_libsize / (denoised_libsize + eps)
    denoised = denoised * cell_scale[:, None]

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # --------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)                # original gene totals
        den_gene_sum = denoised.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        scale_factors = np.clip(
            scale_factors,
            1.0 / max(column_scale_clip, 1e-12),
            column_scale_clip,
        )
        denoised = denoised * scale_factors            # broadcast over rows

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Final safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # --------------------------------------------------------------
    # 1️⃣6️⃣  Return dense array (same shape as input)
    # --------------------------------------------------------------
    return denoised
