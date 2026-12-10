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
#  Helper functions – all top‑level as required
# --------------------------------------------------------------

def _select_hvg_dispersion(X_norm: np.ndarray,
                           n_hvg: int,
                           n_bins: int = 20) -> np.ndarray:
    """Seurat‑like HVG selection on a normalised matrix."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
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

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted(data: np.ndarray,
                      diff_op: sp.spmatrix,
                      max_iter: int,
                      weight_scheme: str = "exp",
                      decay: float = 0.5) -> np.ndarray:
    """Diffuse `data` for `max_iter` steps with a selectable weighting."""
    if max_iter <= 0:
        return data.copy()

    cur = data.copy()
    acc = np.zeros_like(data, dtype=np.float64)
    total_w = 0.0

    for i in range(1, max_iter + 1):
        cur = diff_op.dot(cur)  # one diffusion step

        if weight_scheme == "uniform":
            w = 1.0
        elif weight_scheme == "linear":
            w = float(i)
        elif weight_scheme == "exp":
            # later steps receive larger weight
            w = decay ** (max_iter - i)
        else:
            w = 1.0

        acc += w * cur
        total_w += w

    return acc / max(total_w, 1e-12)


def _shrink_small_values_conditional(X: np.ndarray,
                                     beta: float,
                                     thresh: float = 1.0) -> np.ndarray:
    """For 0 < x < thresh replace x → x²/(x+β); zeros stay zero."""
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[large_mask] = X[large_mask]
    return out


def _lowrank_approximation(X: np.ndarray,
                           n_components: int,
                           random_state: Optional[int] = None) -> Tuple[np.ndarray, float]:
    """Truncated‑SVD reconstruction and explained variance fraction."""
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

    if hasattr(svd, "explained_variance_ratio_"):
        var_ratio_sum = float(np.sum(svd.explained_variance_ratio_))
    else:
        var_ratio_sum = 0.0

    # Clip negative entries that may arise from the linear reconstruction
    approx = np.maximum(approx, 0.0)
    return approx, var_ratio_sum


def _gene_variance_weights(X_norm: np.ndarray,
                           eps: float = 1e-12) -> np.ndarray:
    """
    Return a weight ∈[0,1] for every gene: high weight = low variance.
    The weight will be later used to emphasize the low‑rank component
    for low‑variance (noisy) genes.
    """
    gene_var = np.var(X_norm, axis=0)
    v_max = gene_var.max()
    v_min = gene_var.min()
    # Invert variance – low variance → weight close to 1
    w = (v_max - gene_var) / (v_max - v_min + eps)
    return w.astype(np.float64)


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
    lowrank_k: int = 120,
    lowrank_weight: Optional[float] = None,   # if None → dynamic based on variance
    diffusion_weight: Optional[float] = None, # if None computed from lowrank_weight
    # diffusion weighting scheme
    t_weight: str = "exp",                    # "uniform", "linear", "exp"
    diffusion_decay_weight: float = 0.5,      # only used when t_weight == "exp"
    # optional post‑diffusion on the combined matrix (very cheap)
    post_diffuse: bool = True,
    post_t: int = 1,
    post_t_weight: str = "uniform",
    # post‑processing
    blend_alpha: float = 0.85,
    beta_shrink: float = 0.015,
    shrink_thresh: float = 0.6,
    scale_columns: bool = True,
    column_scale_clip: float = 1.5,
    sqrt_const: float = 0.5,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style
    diffusion pipeline with per‑gene weighting of the low‑rank vs diffusion
    components.  The defaults are tuned for the PBMC benchmark and aim to
    improve MSE while comfortably satisfying the Poisson constraint.
    """

    # ------------------------------------------------------------------
    # 0️⃣  Basic checks, RNG, defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    # ---- sensible defaults -------------------------------------------------
    if knn is None:
        knn = max(10, int(0.02 * n_cells))   # a few percent of cells, min 10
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
              f"knn={knn}, t={t}, n_pca={n_pca}, lowrank_k={lowrank_k}")

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # X_norm rows sum to 1, libsize_sqrt = row sums of X_sqrt

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection on the normalised √‑matrix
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
    # 4️⃣  Build cell‑cell graph (PCA internally for speed)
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
    # 5️⃣  Diffuse the *full* normalised √‑matrix with weighting
    # ------------------------------------------------------------------
    diffused = _diffuse_weighted(
        X_norm,
        diff_op,
        max_iter=t,
        weight_scheme=t_weight,
        decay=diffusion_decay_weight,
    ) if t > 0 else X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation and variance ratio
    # ------------------------------------------------------------------
    lowrank, var_ratio = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Determine global component weights
    # ------------------------------------------------------------------
    if lowrank_weight is None:
        lowrank_weight = np.clip(var_ratio, 0.0, 1.0)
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
        print("[magic_denoise] global component weights – lowrank:",
              f"{lowrank_weight:.3f}, diffusion: {diffusion_weight:.3f}")

    # ------------------------------------------------------------------
    # 8️⃣  Per‑gene weighting (low‑variance genes → more low‑rank)
    # ------------------------------------------------------------------
    gene_lowrank_weight = _gene_variance_weights(X_norm)   # ∈[0,1]
    # convert to column vectors for broadcasting
    w_lr = lowrank_weight * gene_lowrank_weight      # weight for low‑rank per gene
    w_df = diffusion_weight * (1.0 - gene_lowrank_weight)  # weight for diffusion per gene
    denom = w_lr + w_df
    # avoid division by zero – if both are zero we fall back to uniform mixing
    denom = np.where(denom == 0, 1.0, denom)

    # column‑wise weighted average
    combined = (lowrank * w_lr + diffused * w_df) / denom

    # ------------------------------------------------------------------
    # 9️⃣  Optional second‑pass diffusion on the combined matrix
    # ------------------------------------------------------------------
    if post_diffuse and post_t > 0:
        combined = _diffuse_weighted(
            combined,
            diff_op,
            max_iter=post_t,
            weight_scheme=post_t_weight,
            decay=diffusion_decay_weight,
        )

    # ------------------------------------------------------------------
    # 🔟   Row‑normalise again (required for the inverse √‑transform)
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
    denoised = np.square(combined_norm)                # (√‑space)² ≈ counts
    denoised = denoised * libsize_sqrt[:, None]        # broadcast to rows

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)               # original totals per gene
        den_gene_sum = denoised.sum(axis=0)            # totals after denoising
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        # Clip extreme amplification / attenuation (tighter than original)
        scale_factors = np.clip(
            scale_factors,
            1.0 / max(column_scale_clip, 1e-12),
            column_scale_clip,
        )
        denoised = denoised * scale_factors           # broadcasting over rows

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
