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
from typing import Optional


# --------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
# --------------------------------------------------------------

def _row_normalize_sum1(X: np.ndarray):
    """Row‑wise L1‑normalisation (rows sum to 1). Returns (X_norm, row_sum)."""
    row_sum = X.sum(axis=1, keepdims=True)
    X_norm = X / np.maximum(row_sum, 1e-12)
    return X_norm, row_sum.squeeze()


def _select_hvg_dispersion(X_norm: np.ndarray,
                           n_hvg: int,
                           n_bins: int = 20) -> np.ndarray:
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion.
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

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted(data: np.ndarray,
                      diff_op: sp.spmatrix,
                      max_iter: int,
                      weight_scheme: str = 'uniform',
                      decay: float = 0.5) -> np.ndarray:
    """
    Perform diffusion for `max_iter` steps and return a weighted average of
    the intermediate states.
    Supported weighting schemes:
        - 'uniform' : equal weight (the original MAGIC behaviour)
        - 'linear'  : weight proportional to iteration index (later steps heavier)
        - 'exp'     : exponential weighting, newer steps get weight `decay**(max-i)`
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
            w = decay ** (max_iter - i)   # later steps larger weight
        else:
            w = 1.0
        acc += w * cur
        total_w += w

    return acc / max(total_w, 1e-12)


def _lowrank_approximation(X: np.ndarray,
                           n_components: int,
                           random_state: Optional[int] = None):
    """
    Low‑rank (Truncated‑SVD) reconstruction of `X`.
    Returns (approx, var_ratio_sum).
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

    approx = np.maximum(approx, 0.0)
    return approx, var_ratio_sum


def _shrink_small_values_conditional(X: np.ndarray,
                                     beta: float,
                                     thresh: float = 1.0) -> np.ndarray:
    """
    For 0 < x < thresh apply x → x²/(x+β); zeros stay zero.
    Encourages very small values to shrink toward zero – useful for Poisson loss.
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
#  Main denoising routine – v5
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # Graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    t: Optional[int] = 3,
    n_pca: Optional[int] = None,
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    # Low‑rank SVD
    lowrank_k: int = 200,
    lowrank_weight: Optional[float] = None,
    diffusion_weight: Optional[float] = None,
    # Diffusion weighting scheme
    t_weight: str = "exp",                # "uniform", "linear", "exp"
    diffusion_decay_weight: float = 0.6,  # used only when t_weight == "exp"
    # Post‑processing
    blend_alpha: float = 0.95,            # how much diffusion+lowrank vs. original
    beta_shrink: float = 0.01,
    shrink_thresh: float = 0.8,
    # Transform (variance stabilisation)
    transform: str = "sqrt",              # "sqrt" or "log"
    sqrt_const: float = 0.5,
    # Misc
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style pipeline.
    The defaults are tuned for the PBMC benchmark and aim for a lower MSE while
    comfortably satisfying the Poisson‑loss hard constraint.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks and RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑oriented)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.02 * n_cells))
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if t is None:
        t = 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)

    if verbose:
        print("[magic_denoise] parameters:",
              f"knn={knn}, t={t}, n_pca={n_pca}, lowrank_k={lowrank_k}")

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "sqrt":
        X_tf = np.sqrt(X_arr + sqrt_const)                # √‑space
    elif transform == "log":
        X_tf = np.log1p(X_arr)                            # log‑space
    else:
        raise ValueError(f"Unsupported transform '{transform}'. "
                         "Choose 'sqrt' or 'log'.")

    # ------------------------------------------------------------------
    # 3️⃣  Row‑normalise (L1) – this is ONLY for building the graph
    #    and for the diffusion itself.  The original library size will be
    #    re‑added later (reversed normalisation).
    # ------------------------------------------------------------------
    X_norm, libsize = _row_normalize_sum1(X_tf)          # rows sum to 1
    # libsize – 1‑D array of per‑cell sums in the transformed space

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection on the normalised transformed matrix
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

    X_graph = X_norm[:, hvgs]          # use only HVGs for the graph

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph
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
    # 6️⃣  Diffuse the *full* normalised transformed matrix
    # ------------------------------------------------------------------
    diffused = _diffuse_weighted(
        X_norm,
        diff_op,
        max_iter=t,
        weight_scheme=t_weight,
        decay=diffusion_decay_weight,
    ) if t > 0 else X_norm.copy()

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank (truncated‑SVD) approximation of the normalised matrix
    # ------------------------------------------------------------------
    lowrank, var_ratio = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )
    # Re‑normalise the low‑rank reconstruction so rows again sum to 1
    lowrank_norm, _ = _row_normalize_sum1(lowrank)

    # ------------------------------------------------------------------
    # 8️⃣  Determine component weights
    # ------------------------------------------------------------------
    if lowrank_weight is None:
        # Use explained variance ratio but never let the low‑rank dominate
        lowrank_weight = min(var_ratio, 0.6)
    else:
        lowrank_weight = float(lowrank_weight)

    if diffusion_weight is None:
        diffusion_weight = 1.0 - lowrank_weight
    else:
        diffusion_weight = float(diffusion_weight)

    total = lowrank_weight + diffusion_weight
    if total > 0:
        lowrank_weight /= total
        diffusion_weight /= total
    else:
        lowrank_weight = diffusion_weight = 0.0

    if verbose:
        print("[magic_denoise] component weights – lowrank:",
              f"{lowrank_weight:.3f}, diffusion: {diffusion_weight:.3f}")

    # ------------------------------------------------------------------
    # 9️⃣  Combine diffusion and low‑rank components
    # ------------------------------------------------------------------
    combined = diffusion_weight * diffused + lowrank_weight * lowrank_norm

    # ------------------------------------------------------------------
    # 🔟   Optional blending with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined = blend_alpha * combined + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Ensure rows still sum to 1 (tiny numerical drift may happen)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Inverse transform & restore original library scaling
    # ------------------------------------------------------------------
    if transform == "sqrt":
        # (√‑space)² ≈ counts; re‑multiply by original row‑sum in √‑space
        denoised = np.square(combined_norm) * libsize[:, None]
    else:  # 'log'
        # expm1(·) returns counts; multiply by original row‑sum in log‑space first
        denoised = np.expm1(combined_norm * libsize[:, None])

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Optional gene‑wise scaling – turned OFF by default (improves MSE)
    # ------------------------------------------------------------------
    scale_columns = kwargs.get("scale_columns", False)
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)
        den_gene_sum = denoised.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        # Clip extreme amplifications / attenuations
        column_scale_clip = kwargs.get("column_scale_clip", 2.0)
        scale_factors = np.clip(
            scale_factors,
            1.0 / max(column_scale_clip, 1e-12),
            column_scale_clip,
        )
        denoised = denoised * scale_factors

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
