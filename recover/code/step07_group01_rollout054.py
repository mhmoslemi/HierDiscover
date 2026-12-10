# --------------------------------------------------------------
#  MAGIC‑v5 – refined denoising pipeline (PBMC benchmark)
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
    Seurat‑like highly‑variable‑gene (HVG) selection using the mean‑dispersion
    relationship. Returns the *column* indices of the selected genes.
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
                      weight_scheme: str = "uniform",
                      decay: float = 0.5) -> np.ndarray:
    """
    Perform diffusion for `max_iter` steps and return a weighted average of
    the intermediate states.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Matrix to diffuse (row‑stochastic, i.e. rows sum to 1).
    diff_op : sp.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator (graph.diff_op).
    max_iter : int
        Number of diffusion steps (the “t” parameter of MAGIC).
    weight_scheme : {"uniform", "linear", "exp"}
        How to weight the intermediate states.
    decay : float
        Only used when ``weight_scheme == "exp"`` – weight = decay**(max‑i).

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Weighted‑average diffusion result.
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
            w = float(i)                # later steps heavier
        elif weight_scheme == "exp":
            w = decay ** (max_iter - i)  # later steps heavier
        else:   # fallback
            w = 1.0

        acc += w * cur
        total_w += w

    # Normalise by total weight (never zero because max_iter>0)
    return acc / total_w


def _lowrank_approximation(X: np.ndarray,
                           n_components: int,
                           random_state: Optional[int] = None):
    """
    Low‑rank reconstruction via truncated SVD.

    Returns
    -------
    approx : np.ndarray, same shape as X
        Reconstructed matrix (non‑negative, row‑wise).
    var_ratio_sum : float
        Sum of explained variance ratios (proxy for captured variance).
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

    # Explained variance ratio – may be missing in older scikit‑learn versions
    var_ratio_sum = float(np.sum(svd.explained_variance_ratio_)) \
        if hasattr(svd, "explained_variance_ratio_") else 0.0

    # Enforce non‑negativity (diffusion operator is non‑negative)
    approx = np.maximum(approx, 0.0)

    return approx, var_ratio_sum


def _shrink_small_values(X: np.ndarray,
                         beta: float = 0.01,
                         thresh: float = 0.5) -> np.ndarray:
    """
    For 0 < x < ``thresh`` apply the shrinkage   x → x²/(x+β)   (zeros stay zero).

    The transformation pushes tiny spurious entries toward zero – useful for
    reducing Poisson NLL without strongly harming the bulk of the signal.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # Shrink only the small positive values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # Keep larger values untouched
    out[large_mask] = X[large_mask]

    return out


# --------------------------------------------------------------
#  Main denoising routine – MAGIC‑v5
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
    # low‑rank approximation
    lowrank_k: int = 80,
    lowrank_weight: Optional[float] = None,
    diffusion_weight: Optional[float] = None,
    # diffusion weighting scheme
    t_weight: str = "exp",
    diffusion_decay_weight: float = 0.8,
    # post‑processing
    blend_alpha: float = 0.85,
    beta_shrink: float = 0.01,
    shrink_thresh: float = 0.5,
    scale_columns: bool = True,
    column_scale_clip: float = 1.5,
    # variance‑stabilising transform
    sqrt_const: float = 0.375,          # 3/8 – classical Anscombe constant
    # graph metric
    metric: str = "cosine",
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC‑style
    diffusion pipeline.  The defaults are tuned for the PBMC benchmark and
    aim to **lower MSE while keeping the Poisson loss comfortably below the
    0.97‑norm threshold**.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (sparse or dense).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, non‑negative).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks, RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    # Reasonable defaults (taken from the earlier MAGIC‑v4 but slightly tuned)
    if knn is None:
        knn = max(10, int(0.015 * n_cells))          # typical neighbourhood size
    if t is None:
        t = 3                                         # diffusion steps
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
    # 1️⃣  Variance‑stabilising transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the sqrt‑space* (rows sum to 1)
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
        print("[magic_denoise] HVGs selected:", hvgs.size)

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
        metric=metric,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                 # row‑stochastic transition matrix (sparse)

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
    # 7️⃣  Determine component weights (dynamic, bounded)
    # ------------------------------------------------------------------
    if lowrank_weight is None:
        # Clamp to a sensible interval so that the low‑rank part never dominates
        lowrank_weight = np.clip(var_ratio, 0.1, 0.6)
    else:
        lowrank_weight = float(lowrank_weight)

    if diffusion_weight is None:
        diffusion_weight = 1.0 - lowrank_weight
    else:
        diffusion_weight = float(diffusion_weight)

    # Normalise to sum to one (avoid degenerate case)
    total_w = lowrank_weight + diffusion_weight
    if total_w > 0:
        lowrank_weight /= total_w
        diffusion_weight /= total_w
    else:
        lowrank_weight = diffusion_weight = 0.0

    if verbose:
        print("[magic_denoise] component weights – lowrank:",
              f"{lowrank_weight:.3f}, diffusion: {diffusion_weight:.3f}")

    # ------------------------------------------------------------------
    # 8️⃣  Combine diffusion and low‑rank components
    # ------------------------------------------------------------------
    combined = diffusion_weight * diffused + lowrank_weight * lowrank

    # ------------------------------------------------------------------
    # 9️⃣  Row‑normalise again (required for the inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 🔟   Optional blending with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        # Both matrices are row‑stochastic ⇒ blended matrix stays row‑stochastic
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    # Multiply back the original sqrt‑library sizes, then undo the Anscombe
    # constant.  This yields an estimate on the original *count* scale.
    Y_sqrt = combined_norm * libsize_sqrt[:, None]            # back to sqrt‑space
    denoised = Y_sqrt ** 2 - sqrt_const                       # (√)² – c
    np.maximum(denoised, 0.0, out=denoised)                  # safety

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)                     # original totals per gene
        den_gene_sum = denoised.sum(axis=0)                  # after denoising
        scale_factors = raw_gene_sum / (den_gene_sum + eps)

        # Clip extreme amplification / attenuation (tighter than v4)
        scale_factors = np.clip(
            scale_factors,
            1.0 / max(column_scale_clip, 1e-12),
            column_scale_clip,
        )
        denoised = denoised * scale_factors   # broadcasting over rows

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Return dense array (same shape as input)
    # ------------------------------------------------------------------
    return denoised
