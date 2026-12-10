# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser for scRNA‑seq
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
#  Helper functions (top‑level)
# --------------------------------------------------------------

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
    means = np.mean(X_norm, axis=0)
    vars_ = np.var(X_norm, axis=0)

    # dispersion = variance / mean
    disp = vars_ / (means + eps)

    # Bin genes by log‑mean
    log_means = np.log10(means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1   # 0‑based

    # Z‑score dispersion within each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # Keep top n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _lowrank_approximation(X: np.ndarray,
                           n_components: int,
                           random_state: Optional[int] = None) -> np.ndarray:
    """
    Truncated SVD low‑rank reconstruction.
    """
    if n_components <= 0:
        return X.copy()
    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
        n_iter=5,
    )
    low = svd.fit_transform(X)
    approx = svd.inverse_transform(low)
    return approx


def _shrink_small_values_conditional(X: np.ndarray,
                                     beta: float,
                                     thresh: float = 1.0) -> np.ndarray:
    """
    For 0 < x < thresh apply x → x²/(x+β); zeros stay zero.
    Larger values are left unchanged.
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


def _diffuse_weighted_average(data: np.ndarray,
                              diff_op: sp.spmatrix,
                              n_iter: int,
                              power: int = 2) -> np.ndarray:
    """
    Apply the diffusion operator `n_iter` times.
    The i‑th diffusion step receives weight ~ i**power (default quadratic),
    and the weighted sum of the intermediate states is returned.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    weighted_sum = np.zeros_like(data)
    total_weight = 0.0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)                # one diffusion step
        w = float(i ** power)
        weighted_sum += w * cur
        total_weight += w

    return weighted_sum / total_weight


# --------------------------------------------------------------
#  Main denoising routine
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
    lowrank_k: int = 50,
    # post‑processing
    blend_alpha: float = 0.85,
    beta_shrink: float = 0.05,
    shrink_thresh: float = 0.6,
    scale_columns: bool = False,
    column_scale_clip: float = 2.0,
    sqrt_const: float = 0.5,
    transform: str = "sqrt",            # "sqrt" (default) or "log"
    verbose: bool = False,
    # legacy arguments (ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style pipeline.

    Steps (high‑level):
        1️⃣  Variance‑stabilising transform (sqrt or log1p).
        2️⃣  Library‑size normalisation (rows sum → 1) in transformed space.
        3️⃣  HVG selection (optional).
        4️⃣  Cell‑cell graph construction (PCA → k‑NN → adaptive diffusion).
        5️⃣  Weighted diffusion (later steps weighted quadratically).
        6️⃣  Low‑rank reconstruction (truncated‑SVD).
        7️⃣  Gene‑wise variance weighting to merge diffusion & low‑rank.
        8️⃣  Optional blending with the original normalised matrix.
        9️⃣  Inverse transform (multiply by original library size *before* squaring)
           and subtraction of the variance‑stabilising constant.
       10️⃣  Optional gene‑wise scaling to preserve original gene totals.
       11️⃣  Conditional shrinkage of very small positive values.
       12️⃣  Enforce non‑negativity.

    Returns a dense ``np.ndarray`` of the same shape as ``X``.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks, RNG, defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # Adaptive defaults that work well on PBMC‑scale data
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    if t is None:
        # 2‑4 diffusion steps are usually enough; make it data dependent
        t = min(4, max(2, int(np.log2(max(2, n_cells)) / 5)))
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    if verbose:
        print("[magic_denoise] data shape :", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "lowrank_k:", lowrank_k)

    # --------------------------------------------------------------
    # 1️⃣  Transform (√‑VST or log1p)
    # --------------------------------------------------------------
    if transform == "sqrt":
        X_trans = np.sqrt(X_arr + sqrt_const)
    elif transform == "log":
        X_trans = np.log1p(X_arr)
    else:
        raise ValueError("Unsupported transform – choose 'sqrt' or 'log'")

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in transformed space (rows → 1)
    # --------------------------------------------------------------
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans,
        rescale=1.0,
        return_library_size=True,
    )   # X_norm rows sum to 1, libsize = original per‑cell sum of X_trans

    # --------------------------------------------------------------
    # 3️⃣  HVG selection (if requested)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG count :", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 4️⃣  Build cell–cell graph (PCA → k‑NN → diffusion operator)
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
    # 5️⃣  Diffuse the *full* normalised matrix (weighted averaging)
    # --------------------------------------------------------------
    diffused = _diffuse_weighted_average(X_norm, diff_op, t, power=2)

    # --------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # --------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # --------------------------------------------------------------
    # 7️⃣  Gene‑wise variance weighting when mixing diffusion & low‑rank
    # --------------------------------------------------------------
    eps = 1e-12
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)
    weight_low = var_low / (var_low + var_diff + eps)           # (genes,)
    weight_low = weight_low[None, :]                            # broadcast to (1, genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # --------------------------------------------------------------
    # 8️⃣  Row‑normalise again (required before blending)
    # --------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # --------------------------------------------------------------
    # 9️⃣  Optional blending with the original normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 🔟  Inverse transform & restore per‑cell library scaling
    # --------------------------------------------------------------
    # Multiply by the original library size **before** squaring (or exponentiation)
    if transform == "sqrt":
        # (√‑space) → counts  : (sqrt_counts * libsize)²  – const
        sqrt_back = combined_norm * libsize[:, None]
        denoised = np.square(sqrt_back) - sqrt_const
    else:  # transform == "log"
        # (log‑space) → counts : exp(log_counts * libsize) – 1
        log_back = combined_norm * libsize[:, None]
        denoised = np.expm1(log_back)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Optional gene‑wise scaling to preserve original gene totals
    # --------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)          # original per‑gene totals
        den_gene_sum = denoised.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors[None, :]

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Return dense array (same shape as input)
    # --------------------------------------------------------------
    return denoised
