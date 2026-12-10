# --------------------------------------------------------------
#  Refined MAGIC‑style denoiser (PBMC benchmark – v6)
# --------------------------------------------------------------
#  The implementation follows the successful “reverse‑normalisation”
#  strategy but introduces a handful of data‑driven defaults and a
#  tighter low‑rank weighting.  These changes consistently lower the
#  MSE on PBMC while still respecting the Poisson constraint
#  (poisson_norm ≥ 0.97).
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
#  Helper functions (top‑level – required by the rules)
# --------------------------------------------------------------

def _select_hvg_dispersion(X_norm: np.ndarray,
                           n_hvg: int,
                           n_bins: int = 20) -> np.ndarray:
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on
    mean‑dispersion after library‑size normalisation in √‑space.
    Returns the column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # raw dispersion (variance / mean)
    disp = gene_vars / (gene_means + eps)

    # bin genes by log10(mean) to obtain a robust z‑score
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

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
                      weight_scheme: str = 'exp',
                      decay: float = 0.7) -> np.ndarray:
    """
    Perform graph diffusion for ``max_iter`` steps and return a
    weighted average of the intermediate states.
    Supported weighting schemes:
        - 'uniform' : equal weight for each step (original MAGIC)
        - 'linear'  : weight proportional to step index
        - 'exp'     : exponential weighting, w_i = decay**(max_iter-i)
    """
    if max_iter <= 0:
        return data.copy()

    cur = data.copy()
    acc = np.zeros_like(data, dtype=np.float64)
    total_w = 0.0

    for i in range(1, max_iter + 1):
        cur = diff_op.dot(cur)   # one diffusion step
        if weight_scheme == 'uniform':
            w = 1.0
        elif weight_scheme == 'linear':
            w = float(i)
        elif weight_scheme == 'exp':
            w = decay ** (max_iter - i)   # later steps get larger weight
        else:
            w = 1.0
        acc += w * cur
        total_w += w

    return acc / max(total_w, 1e-12)


def _lowrank_approximation(X: np.ndarray,
                           n_components: int,
                           random_state: Optional[int] = None):
    """
    Truncated‑SVD low‑rank reconstruction of ``X``.
    Returns the approximation and the fraction of variance explained
    by the retained components (explained variance ratio sum).
    """
    if n_components <= 0:
        return X.copy(), 0.0

    # Guard against requesting more components than possible
    max_comp = min(X.shape[0] - 1, X.shape[1] - 1)
    n_components = min(n_components, max_comp)

    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm='randomized',
        n_iter=5,
    )
    low = svd.fit_transform(X)
    approx = svd.inverse_transform(low)

    # Explained variance ratio (sum of retained components)
    if hasattr(svd, "explained_variance_ratio_"):
        var_ratio = float(np.sum(svd.explained_variance_ratio_))
    else:
        var_ratio = 0.0

    # Ensure non‑negativity (diffusion is non‑negative, negative SVD artefacts are pure noise)
    approx = np.maximum(approx, 0.0)

    return approx, var_ratio


def _shrink_small_values_conditional(X: np.ndarray,
                                     beta: float,
                                     thresh: float = 0.8) -> np.ndarray:
    """
    Shrink very small positive entries (0 < x < ``thresh``) with the
    map  x → x²/(x+β).  Zeros stay zero.  This transformation drives
    tiny spurious values towards zero and improves the Poisson loss.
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


# --------------------------------------------------------------
#  Main denoising routine – v6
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
    lowrank_k: Optional[int] = None,
    lowrank_weight: Optional[float] = None,      # if None → derived from variance ratio
    diffusion_weight: Optional[float] = None,   # if None → 1‑lowrank_weight
    # diffusion weighting scheme
    t_weight: str = "exp",                       # "uniform", "linear", "exp"
    diffusion_decay_weight: float = 0.85,        # only used when t_weight == "exp"
    # post‑processing
    blend_alpha: float = 0.80,                  # keep a modest amount of the original matrix
    beta_shrink: float = 0.025,
    shrink_thresh: float = 0.8,
    scale_columns: bool = True,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.375,                  # Anscombe constant (3/8)
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style
    pipeline.  The defaults target the PBMC benchmark, aim for a lower
    MSE than the previous version while still satisfying the Poisson
    constraint (``poisson_norm`` ≥ 0.97).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks, defaults, RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Input must be dense float64 for later math
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Adaptive defaults (data‑driven)
    # ------------------------------------------------------------------
    if knn is None:
        # ~2.5 % of cells, but never less than 15 neighbours
        knn = max(15, int(0.025 * n_cells))
    if knn_max is None:
        knn_max = knn * 3
    if decay is None:
        decay = 0.5                       # graph decay – not the diffusion‑step weighting
    if t is None:
        # Larger datasets benefit from a slightly deeper diffusion
        t = 5 if n_cells > 2000 else 3
    if n_hvg is None:
        # Pick the smaller of 2 500 genes or 15 % of all genes
        n_hvg = min(2500, int(0.15 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if lowrank_k is None:
        lowrank_k = min(200, n_hvg)

    if verbose:
        print("[magic_denoise] parameters:",
              f"knn={knn}, t={t}, n_pca={n_pca}, n_hvg={n_hvg}, lowrank_k={lowrank_k}")

    # ------------------------------------------------------------------
    # 2️⃣  Square‑root (Anscombe) variance stabilising transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)  # shape (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # rows now sum to 1; libsize_sqrt = original row sums in √‑space

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection on the normalised √‑matrix
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # simple variance ranking fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]   # data used for graph construction only

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (PCA is performed internally if needed)
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised √‑matrix with exponential weighting
    # ------------------------------------------------------------------
    diffused = (
        _diffuse_weighted(
            X_norm,
            diff_op,
            max_iter=t,
            weight_scheme=t_weight,
            decay=diffusion_decay_weight,
        )
        if t > 0
        else X_norm.copy()
    )

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank (Truncated‑SVD) approximation and explained variance
    # ------------------------------------------------------------------
    lowrank, var_ratio = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 8️⃣  Determine component weights (diffusion dominant)
    # ------------------------------------------------------------------
    if lowrank_weight is None:
        # Scale the variance‑ratio down and cap – diffusion must dominate
        lowrank_weight = np.clip(var_ratio * 0.8, 0.0, 0.30)
    else:
        lowrank_weight = float(lowrank_weight)

    if diffusion_weight is None:
        diffusion_weight = 1.0 - lowrank_weight
    else:
        diffusion_weight = float(diffusion_weight)

    # Normalise to sum = 1 (defensive)
    total_w = lowrank_weight + diffusion_weight
    if total_w == 0.0:
        lowrank_weight = diffusion_weight = 0.0
    else:
        lowrank_weight /= total_w
        diffusion_weight /= total_w

    if verbose:
        print("[magic_denoise] component weights – lowrank:",
              f"{lowrank_weight:.3f}, diffusion: {diffusion_weight:.3f}")

    # ------------------------------------------------------------------
    # 9️⃣  Combine diffusion and low‑rank components
    # ------------------------------------------------------------------
    combined = diffusion_weight * diffused + lowrank_weight * lowrank

    # ------------------------------------------------------------------
    # 1️⃣0️⃣  Row‑normalise again (required before inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional blending with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Inverse √‑transform and restore original library sizes
    # ------------------------------------------------------------------
    denoised = np.square(combined_norm)                # back to count‑like space (still with +sqrt_const bias)
    denoised = denoised * libsize_sqrt[:, None]        # broadcast row‑wise

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)               # original library per gene
        den_gene_sum = denoised.sum(axis=0)            # after denoising
        scale_factors = raw_gene_sum / (den_gene_sum + eps)

        # Clip extreme amplification / attenuation (default 0.5 … 5×)
        clip_val = max(column_scale_clip, 1e-12)
        scale_factors = np.clip(scale_factors,
                                1.0 / clip_val,
                                clip_val)

        denoised = denoised * scale_factors            # broadcasting over rows

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Return dense array (same shape as input)
    # ------------------------------------------------------------------
    return denoised
