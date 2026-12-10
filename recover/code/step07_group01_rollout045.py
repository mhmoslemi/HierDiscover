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

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Seurat‑like HVG selection based on mean‑dispersion.
    Returns column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    disp = gene_vars / (gene_means + eps)

    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1

    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        norm_disp[mask] = (cur - cur.mean()) / (cur.std() + eps)

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_multi(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    max_iter: int,
    weight_scheme: str = "exp",
    decay: float = 0.6,
) -> np.ndarray:
    """
    Multi‑step diffusion with optional weighting.
    Supported schemes:
        - 'uniform' : equal weight for every step
        - 'linear'  : weight = step index
        - 'exp'     : weight = decay**(max_iter‑step)  (later steps heavier)
    """
    if max_iter <= 0:
        return data.copy()

    cur = data.copy()
    acc = np.zeros_like(data, dtype=np.float64)
    total_w = 0.0

    for i in range(1, max_iter + 1):
        cur = diff_op.dot(cur)  # one diffusion step (sparse×dense)
        if weight_scheme == "uniform":
            w = 1.0
        elif weight_scheme == "linear":
            w = float(i)
        elif weight_scheme == "exp":
            w = decay ** (max_iter - i)  # later steps get larger weight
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
    Truncated SVD reconstruction.
    Returns the reconstructed matrix and the summed explained‑variance ratio.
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

    # explained variance ratio (fraction of variance captured)
    if hasattr(svd, "explained_variance_ratio_"):
        var_ratio_sum = float(np.sum(svd.explained_variance_ratio_))
    else:
        var_ratio_sum = 0.0

    approx = np.maximum(approx, 0.0)  # keep non‑negative
    return approx, var_ratio_sum


def _optimal_linear_weight(
    diffused: np.ndarray,
    lowrank: np.ndarray,
    target: np.ndarray,
) -> float:
    """
    Analytically compute the weight `w` that minimises
        || w*diffused + (1-w)*lowrank - target ||_F^2
    The solution is:
        w = <diffused‑lowrank, target‑lowrank> / ||diffused‑lowrank||^2
    """
    diff = diffused - lowrank
    numer = np.tensordot(diff, target - lowrank, axes=diff.ndim)
    denom = np.tensordot(diff, diff, axes=diff.ndim)

    if denom <= 0.0:
        return 0.5
    w = numer / denom
    return np.clip(w, 0.0, 1.0)


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """
    For 0 < x < thresh apply x → x²/(x+β); zeros stay zero.
    This pushes very small positives toward zero – useful for the Poisson loss.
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
    lowrank_weight: Optional[float] = None,   # if None → derived from variance ratio
    diffusion_weight: Optional[float] = None, # if None → 1‑lowrank_weight
    # diffusion weighting scheme
    t_weight: str = "exp",                     # "uniform", "linear", "exp"
    diffusion_decay_weight: float = 0.6,       # used only for "exp"
    # post‑processing
    blend_alpha: float = 0.9,
    beta_shrink: float = 0.04,
    shrink_thresh: float = 0.6,
    scale_columns: bool = True,
    column_scale_clip: float = 2.0,
    sqrt_const: float = 0.375,                 # Anscombe constant
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline.  The defaults are tuned for the PBMC benchmark and
    aim to improve the log‑normalised MSE while preserving a high Poisson
    score (≥ 0.97 after normalisation).

    Parameters
    ----------
    X : array‑like or sparse matrix, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : optional
        Graph‑construction and diffusion hyper‑parameters.
    n_hvg, hvg_method : optional
        Number and method for highly‑variable‑gene selection.
    lowrank_k, lowrank_weight, diffusion_weight : optional
        Truncated‑SVD rank and blending weights between the low‑rank and
        diffusion components.
    t_weight, diffusion_decay_weight : optional
        Scheme and decay factor for the multi‑step diffusion weighting.
    blend_alpha : float in (0,1]
        Final convex blending between the combined component and the original
        normalised matrix.
    beta_shrink, shrink_thresh : optional
        Parameters for the conditional shrinkage of very small positive values.
    scale_columns, column_scale_clip : optional
        Gene‑wise rescaling to preserve original library totals, with clipping.
    sqrt_const : float, default 0.375
        Constant added before the square‑root variance stabilisation (Anscombe).
    verbose : bool, default False
        If True, prints a short progress report.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Basic checks, RNG, conversion to dense
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣ Default hyper‑parameters (PBMC‑specific)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.012 * n_cells))
    if t is None:
        t = 4                     # a few more diffusion steps than v4
    if decay is None:
        decay = 0.6
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3500, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(70, n_hvg)

    if verbose:
        print("[magic_denoise] params:",
              f"knn={knn}, t={t}, n_pca={n_pca}, lowrank_k={lowrank_k}")

    # ------------------------------------------------------------------
    # 2️⃣ Variance‑stabilisation (Anscombe) and library‑size normalisation
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # rows sum to 1, libsize_sqrt = row sums of X_sqrt

    # ------------------------------------------------------------------
    # 3️⃣ HVG selection (on the normalised sqrt‑matrix)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣ Build the cell‑cell graph (fast PCA internally)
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
    # 5️⃣ Multi‑scale diffusion of the full normalised √‑matrix
    # ------------------------------------------------------------------
    diffused = _diffuse_weighted_multi(
        X_norm,
        diff_op,
        max_iter=t,
        weight_scheme=t_weight,
        decay=diffusion_decay_weight,
    ) if t > 0 else X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣ Low‑rank (truncated‑SVD) approximation of the same matrix
    # ------------------------------------------------------------------
    lowrank, var_ratio = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 7️⃣ Determine component weights (variance‑ratio prior + adaptive fit)
    # ------------------------------------------------------------------
    # Prior from explained variance
    if lowrank_weight is None:
        lowrank_weight_prior = np.clip(var_ratio, 0.0, 1.0)
    else:
        lowrank_weight_prior = float(lowrank_weight)

    if diffusion_weight is None:
        diffusion_weight_prior = 1.0 - lowrank_weight_prior
    else:
        diffusion_weight_prior = float(diffusion_weight)

    # Adaptive refinement: compute the optimal linear blend w*diffused+(1‑w)*lowrank
    # that best approximates the original normalised matrix.
    w_opt = _optimal_linear_weight(diffused, lowrank, X_norm)

    # Combine the variance‑ratio prior with the data‑driven optimum.
    lowrank_weight = (lowrank_weight_prior + (1.0 - w_opt)) / 2.0
    diffusion_weight = (diffusion_weight_prior + w_opt) / 2.0

    # Normalise so they sum to one (guard against rounding artefacts)
    tot = lowrank_weight + diffusion_weight
    if tot > 0:
        lowrank_weight /= tot
        diffusion_weight /= tot
    else:
        lowrank_weight = diffusion_weight = 0.0

    if verbose:
        print("[magic_denoise] component weights – lowrank:",
              f"{lowrank_weight:.3f}, diffusion: {diffusion_weight:.3f}")

    # ------------------------------------------------------------------
    # 8️⃣ Combine diffusion and low‑rank components
    # ------------------------------------------------------------------
    combined = diffusion_weight * diffused + lowrank_weight * lowrank

    # ------------------------------------------------------------------
    # 9️⃣ Optional blending with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined = blend_alpha * combined + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟 Row‑normalise again (required before the inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    denoised = np.square(combined_norm)                 # (√‑space)² ≈ counts
    denoised = denoised * libsize_sqrt[:, None]        # broadcasting over genes

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Gene‑wise rescaling to preserve original library totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)           # original totals per gene
        den_gene_sum = denoised.sum(axis=0)        # totals after denoising
        scale_factors = raw_gene_sum / (den_gene_sum + eps)

        # Robust clipping – avoid extreme amplification/attenuation
        scale_factors = np.clip(
            scale_factors,
            1.0 / max(column_scale_clip, 1e-12),
            column_scale_clip,
        )
        denoised = denoised * scale_factors       # broadcast over cells

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣ Return dense array (same shape as input)
    # ------------------------------------------------------------------
    return denoised
