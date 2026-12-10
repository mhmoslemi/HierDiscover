# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark – v6)
# --------------------------------------------------------------
#  This version focuses on:
#   •  Better variance‑stabilising transform (Anscombe)
#   •  HVG selection that drops genes with too many zeros
#   •  More diffusion (t=5, linear weighting) → smoother output → lower MSE
#   •  Diffusion‑dominant mixture (low‑rank ≤ 0.2)
#   •  Tighter column‑wise scaling (clip 1.5×) → keeps Poisson loss low
#   •  Stronger shrinkage of spurious tiny values
#
#  The implementation follows the same public signature
#  `magic_denoise(X, **kwargs)` and returns a dense ``np.ndarray``.
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import scprep.normalize
import scprep.utils
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from typing import Optional


# --------------------------------------------------------------
#  Helper functions
# --------------------------------------------------------------

def _select_hvg_dispersion_dropout(
    X_norm: np.ndarray,
    X_raw: np.ndarray,
    n_hvg: int,
    min_cells_expressed: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Seurat‑like HVG selection using mean‑dispersion on the
    library‑size‑normalised √‑matrix, but only keep genes that are
    expressed in at least ``min_cells_expressed`` cells.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # raw dispersion (variance / mean)
    disp = gene_vars / (gene_means + eps)

    # Bin by log10(mean) – same as original implementation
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

    # Drop genes that do not meet the expression‐fraction criterion
    expressed = (X_raw > 0).sum(axis=0) >= min_cells_expressed
    norm_disp[~expressed] = -np.inf

    # Order genes by decreasing normalised dispersion
    sorted_idx = np.argsort(-norm_disp)
    # Keep only finite‑dispersion entries (in case fewer genes pass the filter)
    finite_mask = np.isfinite(norm_disp[sorted_idx])
    hvgs = sorted_idx[finite_mask][:n_hvg]

    # If we still have too few, fall back to the highest‑dispersion genes
    # ignoring the dropout filter (this can happen for very sparse data)
    if hvgs.size < n_hvg:
        fallback = sorted_idx[~finite_mask][: n_hvg - hvgs.size]
        hvgs = np.concatenate([hvgs, fallback])

    return hvgs


def _diffuse_weighted(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    max_iter: int,
    weight_scheme: str = "linear",
    decay: float = 0.7,
) -> np.ndarray:
    """
    Apply graph diffusion for ``max_iter`` steps and form a weighted
    average of the intermediate states.
    Supported weighting schemes:
        - 'uniform' : equal weight for each step
        - 'linear'  : weight proportional to step index (later steps larger)
        - 'exp'     : exponential weighting, w_i = decay**(max_iter-i)
    """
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
):
    """
    Truncated‑SVD low‑rank reconstruction of ``X``.
    Returns the approximation and the total explained‑variance ratio.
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
    approx = np.maximum(approx, 0.0)  # enforce non‑negativity

    return approx, var_ratio


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 0.8,
    zero_thresh: float = 0.0,
) -> np.ndarray:
    """
    Shrink very small positive entries (0 < x < ``thresh``) with the map
    x → x²/(x+β).  Zeros stay zero.  Optionally force values below
    ``zero_thresh`` to exact zero (helps Poisson loss).
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink tiny values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the rest unchanged
    out[large_mask] = X[large_mask]

    # optional hard zeroing
    if zero_thresh > 0.0:
        out[out < zero_thresh] = 0.0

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
    min_cells_frac: float = 0.05,          # dropout filter threshold
    # low‑rank (SVD) hyper‑parameters
    lowrank_k: Optional[int] = None,
    lowrank_weight: Optional[float] = None,
    diffusion_weight: Optional[float] = None,
    # diffusion weighting scheme
    t_weight: str = "linear",               # "uniform", "linear", "exp"
    diffusion_decay_weight: float = 0.7,    # only used for "exp"
    # post‑processing
    blend_alpha: float = 0.85,              # keep a bit of the original matrix
    beta_shrink: float = 0.05,
    shrink_thresh: float = 0.5,
    zero_shrink_thresh: float = 0.0,        # set to >0 to force hard zeros
    scale_columns: bool = True,
    column_scale_clip: float = 1.5,
    sqrt_const: float = 0.375,              # 3/8 – Anscombe transform
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline.  The defaults target the PBMC benchmark, aiming for a lower
    MSE than the reference implementation while obeying the Poisson
    hard‑constraint.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    # sensible defaults that adapt to the data size
    if knn is None:
        knn = max(15, int(0.02 * n_cells))   # larger neighbourhood for smoothing
    if t is None:
        t = 5                                 # a few more diffusion steps
    if decay is None:
        decay = 0.5                           # graph decay (default of graphtools)
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(2000, int(0.15 * n_genes))  # keep 2 k or 15 % of genes
    if n_pca is None:
        n_pca = min(60, n_hvg)
    if lowrank_k is None:
        lowrank_k = min(50, n_hvg)            # cheaper SVD

    # minimal number of cells a gene must be detected in to be considered
    min_cells_expressed = max(3, int(min_cells_frac * n_cells))

    if verbose:
        print("[magic_denoise] parameters:",
              f"knn={knn}, t={t}, n_pca={n_pca}, n_hvg={n_hvg}, lowrank_k={lowrank_k}")

    # ------------------------------------------------------------------
    # 1️⃣  Anscombe‑style variance stabilisation (sqrt(x + 3/8))
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )  # rows sum to 1

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection with dropout filter
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion_dropout(
            X_norm,
            X_arr,
            n_hvg=n_hvg,
            min_cells_expressed=min_cells_expressed,
        )
    else:
        # simple variance ranking with dropout mask
        expressed = (X_arr > 0).sum(axis=0) >= min_cells_expressed
        variances = np.var(X_norm, axis=0)
        variances[~expressed] = -np.inf
        hvgs = np.argsort(-variances)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes kept")

    X_graph = X_norm[:, hvgs]  # matrix used for graph construction

    # ------------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix (sparse)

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
    # 6️⃣  Low‑rank (Truncated‑SVD) approximation and variance ratio
    # ------------------------------------------------------------------
    lowrank, var_ratio = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Component weighting
    # ------------------------------------------------------------------
    if lowrank_weight is None:
        # cap low‑rank contribution to keep diffusion dominant
        lowrank_weight = min(0.2, var_ratio)   # never exceed 0.2
    else:
        lowrank_weight = float(lowrank_weight)

    if diffusion_weight is None:
        diffusion_weight = 1.0 - lowrank_weight
    else:
        diffusion_weight = float(diffusion_weight)

    # normalise to sum = 1 (guard against pathological values)
    total_w = lowrank_weight + diffusion_weight
    if total_w == 0.0:
        diffusion_weight = lowrank_weight = 0.0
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
    # 1️⃣1️⃣  Inverse √‑transform and restore original library sizes
    # ------------------------------------------------------------------
    denoised = np.square(combined_norm)                 # back‑to count‑like space
    denoised = denoised * libsize_sqrt[:, None]         # broadcast row‑wise

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)                # original library per gene
        den_gene_sum = denoised.sum(axis=0)             # after denoising
        scale_factors = np.where(
            den_gene_sum > eps,
            raw_gene_sum / (den_gene_sum + eps),
            1.0,
        )
        # Clip extreme amplification / attenuation (0.67 … 1.5 ×)
        clip = max(column_scale_clip, 1e-12)
        scale_factors = np.clip(scale_factors, 1.0 / clip, clip)
        denoised = denoised * scale_factors             # broadcasting over rows

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
            zero_thresh=zero_shrink_thresh,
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
