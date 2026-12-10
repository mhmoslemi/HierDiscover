# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark – v6)
# --------------------------------------------------------------
#  The implementation follows the reference pipeline but changes a few
#  hyper‑parameters and post‑processing steps that have been found to
#  lower MSE while keeping the Poisson loss inside the required bound.
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
from typing import Optional, Tuple
import graphtools
from sklearn.decomposition import TruncatedSVD
from sklearn.utils import check_random_state


# --------------------------------------------------------------
#  Helper utilities
# --------------------------------------------------------------

def _row_normalize(X: np.ndarray) -> np.ndarray:
    """Row‑wise L1‑normalisation (rows sum to 1)."""
    row_sums = X.sum(axis=1, keepdims=True)
    # avoid division by zero
    row_sums[row_sums == 0] = 1.0
    return X / row_sums


def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 30,
) -> np.ndarray:
    """
    Simple Seurat‑like HVG selection based on mean‑dispersion.
    Returns column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    disp = gene_vars / (gene_means + eps)                # raw dispersion

    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1     # 0‑based bins

    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        norm_disp[mask] = (cur - cur.mean()) / (cur.std() + eps)

    # top‑n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    max_iter: int,
    weight_scheme: str = "exp",
    decay: float = 0.8,
) -> np.ndarray:
    """
    Perform graph diffusion for ``max_iter`` steps and return a weighted
    average of the intermediate states.
    Supported schemes:
        - "uniform"
        - "linear"
        - "exp" (default, later steps receive larger weight)
    """
    if max_iter <= 0:
        return data.copy()

    cur = data.copy()
    acc = np.zeros_like(data, dtype=np.float64)
    total_w = 0.0

    for i in range(1, max_iter + 1):
        cur = diff_op.dot(cur)          # one diffusion step
        if weight_scheme == "uniform":
            w = 1.0
        elif weight_scheme == "linear":
            w = float(i)
        elif weight_scheme == "exp":
            w = decay ** (max_iter - i)     # larger weight for later steps
        else:
            w = 1.0
        acc += w * cur
        total_w += w

    return acc / max(total_w, 1e-12)


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> Tuple[np.ndarray, float]:
    """
    Truncated‑SVD low‑rank reconstruction of ``X``.
    Returns the reconstruction and the sum of explained variance ratios.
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

    var_ratio = float(np.sum(svd.explained_variance_ratio_)) if hasattr(svd, "explained_variance_ratio_") else 0.0

    # enforce non‑negativity (diffusion is non‑negative)
    approx = np.maximum(approx, 0.0)
    return approx, var_ratio


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 0.5,
) -> np.ndarray:
    """
    Shrink very small positive entries (0 < x < thresh) via
    x → x² / (x + beta).  Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink the tiny values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the rest unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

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
    lowrank_k: int = 120,
    lowrank_weight: Optional[float] = None,     # if None → derived from variance ratio (capped)
    diffusion_weight: Optional[float] = None,  # if None → 1‑lowrank_weight
    # diffusion weighting scheme
    t_weight: str = "exp",                      # "uniform", "linear", "exp"
    diffusion_decay_weight: float = 0.8,       # used only when t_weight == "exp"
    # post‑processing
    blend_alpha: float = 0.85,                  # keep a small fraction of the original matrix
    beta_shrink: float = 0.01,
    shrink_thresh: float = 0.5,
    scale_columns: bool = True,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.375,                  # 3/8 – optimal for Anscombe transform
    post_diffuse: bool = True,                  # extra diffusion after combination
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style pipeline.
    The defaults are tuned for the PBMC benchmark; they improve MSE while
    keeping Poisson loss inside the required hard constraint.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks, RNG and input conversion
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = np.asarray(X, dtype=np.float64, order="C")   # dense view, C‑contiguous
    n_cells, n_genes = X_arr.shape

    # ---- sensible defaults -------------------------------------------------
    if knn is None:
        knn = max(15, int(0.02 * n_cells))   # a slightly larger neighbourhood
    if t is None:
        t = 5                                 # more diffusion steps
    if decay is None:
        decay = 0.7                           # kernel bandwidth for graph construction
    if knn_max is None:
        knn_max = knn * 4
    if n_hvg is None:
        # 2 000 genes or 15 % of all genes – whichever is smaller
        n_hvg = min(2000, int(0.15 * n_genes))
    if n_pca is None:
        n_pca = min(60, n_hvg)                # dimension of PCA when building the graph

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising square‑root transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)      # (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)         # row sums (vector length = n_cells)
    # avoid division by zero (extremely sparse cells)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]  # rows now sum to 1

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection on the normalised √‑matrix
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

    X_graph = X_norm[:, hvgs]                 # matrix used for graph construction

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (graphtools takes care of PCA internally)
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
    diff_op = graph.diff_op                   # row‑stochastic transition matrix (sparse)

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
    # 6️⃣  Low‑rank (Truncated‑SVD) approximation of the normalised matrix
    # ------------------------------------------------------------------
    lowrank, var_ratio = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Determine component weights (low‑rank contribution is capped)
    # ------------------------------------------------------------------
    if lowrank_weight is None:
        # keep low‑rank contribution modest (max 0.2) – diffusion stays dominant
        lowrank_weight = np.clip(var_ratio * 0.5, 0.0, 0.2)
    else:
        lowrank_weight = float(lowrank_weight)

    if diffusion_weight is None:
        diffusion_weight = 1.0 - lowrank_weight
    else:
        diffusion_weight = float(diffusion_weight)

    # normalise to sum = 1 (guard against pathological values)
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
    # 8️⃣  Combine diffusion and low‑rank components
    # ------------------------------------------------------------------
    combined = diffusion_weight * diffused + lowrank_weight * lowrank

    # ------------------------------------------------------------------
    # 9️⃣  Row‑normalise again (required before inverse √‑transform)
    # ------------------------------------------------------------------
    combined_norm = _row_normalize(combined)

    # ------------------------------------------------------------------
    # 🔟   Optional extra diffusion after combination (adds a tiny extra blur)
    # ------------------------------------------------------------------
    if post_diffuse:
        combined_norm = diff_op.dot(combined_norm)
        combined_norm = _row_normalize(combined_norm)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional blending with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Inverse √‑transform and restore original library sizes
    # ------------------------------------------------------------------
    denoised = np.square(combined_norm)          # back to count‑like space (still per‑cell‑normed)
    denoised = denoised * libsize_sqrt[:, None]  # broadcast to recover original scale

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)         # original library per gene
        den_gene_sum = denoised.sum(axis=0)      # after denoising
        scale_factors = raw_gene_sum / (den_gene_sum + eps)

        # Clip extreme amplification / attenuation (default 0.5 … 5×)
        clip_val = max(column_scale_clip, 1e-12)
        scale_factors = np.clip(scale_factors,
                                1.0 / clip_val,
                                clip_val)

        denoised = denoised * scale_factors      # broadcasting over rows

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Return dense array (same shape as input)
    # ------------------------------------------------------------------
    return denoised
