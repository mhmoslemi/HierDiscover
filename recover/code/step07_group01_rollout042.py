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
#  Helper functions (all top level – no closures)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Simple Seurat‑like HVG selection based on mean‑dispersion scaling.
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


def _diffuse_weighted(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    max_iter: int,
    weight_scheme: str = "uniform",
    decay: float = 0.5,
) -> np.ndarray:
    """
    Perform diffusion for `max_iter` steps and return a weighted average
    of the intermediate states.
    Supported weighting schemes:
        - "uniform": equal weight for all steps
        - "linear" : weight proportional to the iteration index
        - "exp"    : exponential weighting, newer steps get
                     weight `decay**(max_iter - i)`
    """
    if max_iter <= 0:
        return data.copy()

    cur = data.copy()
    acc = np.zeros_like(data, dtype=np.float64)
    total_w = 0.0

    for i in range(1, max_iter + 1):
        cur = diff_op.dot(cur)   # one diffusion step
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

    return acc / max(total_w, 1e-12)


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """
    For 0 < x < thresh apply  x → x²/(x+β) ; zeros stay zero.
    This non‑linear shrinkage pushes tiny positive values toward zero,
    which is beneficial for the Poisson loss.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # leave larger values untouched
    out[large_mask] = X[large_mask]

    return out


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> Tuple[np.ndarray, float]:
    """
    Truncated‑SVD low‑rank reconstruction.
    Returns the reconstructed matrix and the sum of explained variance ratios.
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

    # explained variance ratio (if available)
    if hasattr(svd, "explained_variance_ratio_"):
        var_ratio_sum = float(np.sum(svd.explained_variance_ratio_))
    else:
        var_ratio_sum = 0.0

    # enforce non‑negativity
    approx = np.maximum(approx, 0.0)
    return approx, var_ratio_sum


def _diffuse_lowrank(
    lowrank: np.ndarray,
    diff_op: sp.spmatrix,
    t: int,
    weight_scheme: str,
    decay: float,
) -> np.ndarray:
    """
    Diffuse the low‑rank matrix in exactly the same way as the full matrix.
    """
    if t <= 0:
        return lowrank.copy()
    return _diffuse_weighted(lowrank, diff_op, t, weight_scheme, decay)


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
    # low‑rank SVD hyper‑parameters
    lowrank_k: int = 80,
    lowrank_weight: Optional[float] = None,   # if None – derived from variance
    diffusion_weight: Optional[float] = None,  # if None – 1‑lowrank_weight
    # diffusion weighting scheme
    t_weight: str = "exp",                    # "uniform", "linear", "exp"
    diffusion_decay_weight: float = 0.8,      # used only when t_weight == "exp"
    # extra diffusion of low‑rank component
    lowrank_diffuse: bool = True,
    lowrank_diffuse_weight: Optional[float] = None,   # optional override
    # post‑processing
    blend_alpha: float = 0.85,
    beta_shrink: float = 0.03,
    shrink_thresh: float = 0.9,
    scale_columns: bool = True,
    column_scale_clip: float = 2.0,
    sqrt_const: float = 0.375,                # Anscombe constant (3/8)
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline.  The defaults are tuned for the PBMC benchmark and
    aim to improve MSE while comfortably satisfying the Poisson constraint.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks, random seed
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    # Reasonable defaults (slightly different from v4)
    if knn is None:
        knn = max(15, int(0.018 * n_cells))
    if t is None:
        t = 3
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(60, n_hvg)

    if verbose:
        print("[magic_denoise] parameters:",
              f"knn={knn}, t={t}, n_pca={n_pca}, lowrank_k={lowrank_k}",
              f"sqrt_const={sqrt_const}")

    # ------------------------------------------------------------------
    # 1️⃣  Anscombe‑like variance‑stabilising transform (sqrt(x + a))
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in sqrt‑space (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # rows sum to 1, libsize_sqrt = original row sums of X_sqrt

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection on the normalised sqrt matrix
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (fast PCA internally)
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
    diff_op = graph.diff_op   # row‑stochastic (sparse) transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the full normalised sqrt matrix (main diffusion)
    # ------------------------------------------------------------------
    diffused_full = _diffuse_weighted(
        X_norm,
        diff_op,
        max_iter=t,
        weight_scheme=t_weight,
        decay=diffusion_decay_weight,
    ) if t > 0 else X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank (Truncated‑SVD) approximation
    # ------------------------------------------------------------------
    lowrank, var_ratio = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Optional diffusion of the low‑rank reconstruction
    # ------------------------------------------------------------------
    if lowrank_diffuse:
        lowrank_diffused = _diffuse_lowrank(
            lowrank,
            diff_op,
            t,
            t_weight,
            diffusion_decay_weight,
        )
        # Decide how much weight to give this extra component
        if lowrank_diffuse_weight is None:
            # Give it a modest share of the low‑rank budget (≈25 % of lowrank weight)
            lowrank_diffuse_weight = min(0.1, var_ratio * 0.3)
        lowrank_diffuse_weight = float(lowrank_diffuse_weight)
    else:
        lowrank_diffused = None
        lowrank_diffuse_weight = 0.0

    # ------------------------------------------------------------------
    # 8️⃣  Determine component weights
    # ------------------------------------------------------------------
    # Weight for the pure low‑rank part is the remaining low‑rank budget
    if lowrank_weight is None:
        # Dynamic: use proportion of variance explained by the low‑rank part
        lowrank_weight = max(0.0, min(1.0, var_ratio))
    else:
        lowrank_weight = float(lowrank_weight)

    if diffusion_weight is None:
        diffusion_weight = 1.0 - lowrank_weight
    else:
        diffusion_weight = float(diffusion_weight)

    # Remove the part reserved for lowrank‑diffused (if any)
    lowrank_weight = max(0.0, lowrank_weight - lowrank_diffuse_weight)

    # Normalise the three weights to sum to 1 (unless all are zero)
    total_w = diffusion_weight + lowrank_weight + lowrank_diffuse_weight
    if total_w == 0.0:
        diffusion_weight = lowrank_weight = lowrank_diffuse_weight = 0.0
    else:
        diffusion_weight /= total_w
        lowrank_weight /= total_w
        lowrank_diffuse_weight /= total_w

    if verbose:
        print("[magic_denoise] component weights – diff:",
              f"{diffusion_weight:.3f}, lowrank:",
              f"{lowrank_weight:.3f}, lowrank‑diff:",
              f"{lowrank_diffuse_weight:.3f}")

    # ------------------------------------------------------------------
    # 9️⃣  Combine the three components
    # ------------------------------------------------------------------
    combined = diffusion_weight * diffused_full
    combined += lowrank_weight * lowrank
    if lowrank_diffused is not None:
        combined += lowrank_diffuse_weight * lowrank_diffused

    # ------------------------------------------------------------------
    # 🔟   Row‑normalise again (required before inverse sqrt‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional blending with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    # Square the normalized √‑values, rescale by the original row‑sum of √‑counts,
    # and finally subtract the Anscombe constant to recover raw‑like counts.
    denoised = np.square(combined_norm)                 # (√‑space)²
    denoised = denoised * libsize_sqrt[:, None]        # back to per‑cell scale
    denoised -= sqrt_const                              # exact inverse of sqrt(x + a)
    denoised = np.maximum(denoised, 0.0)                # numerical safety

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Optional gene‑wise scaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)                # original totals per gene
        den_gene_sum = denoised.sum(axis=0)              # after denoising
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        # Clip extreme amplification / attenuation
        scale_factors = np.clip(
            scale_factors,
            1.0 / max(column_scale_clip, 1e-12),
            column_scale_clip,
        )
        denoised = denoised * scale_factors   # broadcasting over rows

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small positive values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Final safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Return dense array (same shape as input)
    # ------------------------------------------------------------------
    return denoised
