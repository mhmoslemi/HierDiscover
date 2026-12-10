# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v2)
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
#  Helper functions – all top‑level, no closures
# --------------------------------------------------------------

def _anscombe_transform(X: np.ndarray, const: float = 3.0 / 8.0) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data:
        y = sqrt(x + const)
    """
    return np.sqrt(X + const)


def _inverse_anscombe(Y: np.ndarray, const: float = 3.0 / 8.0) -> np.ndarray:
    """
    Approximate inverse of the Anscombe transform.
    Since (sqrt(x+const))**2 = x + const,
    we simply square and subtract the constant.
    """
    return np.square(Y) - const


def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Seurat‑like HVG selection based on mean‑dispersion.
    Returns a 1‑D array of column indices.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # raw dispersion
    disp = gene_vars / (gene_means + eps)

    # bin by log10 mean
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

    # z‑score inside each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # keep top n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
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


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """
    For 0 < x < thresh apply    x → x² / (x + β) ;
    zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & ~small_mask

    out = np.zeros_like(X, dtype=np.float64)

    # small values get the shrinkage formula
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # large values are left untouched
    out[large_mask] = X[large_mask]
    return out


def _diffuse_weighted_average(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
    power: int = 2,
) -> np.ndarray:
    """
    Apply the diffusion operator `n_iter` times.
    The i‑th step is weighted by i ** power (default quadratic).
    Returns the weighted average of all intermediate diffusion states.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    weighted_sum = np.zeros_like(data)
    total_weight = 0.0

    for i in range(1, n_iter + 1):
        # one diffusion step
        cur = diff_op.dot(cur)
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
    blend_alpha: float = 0.93,
    beta_shrink: float = 0.08,
    shrink_thresh: float = 0.5,
    scale_columns: bool = False,          # disabled by default (see discussion)
    column_scale_clip: float = 5.0,
    sqrt_const: float = 3.0 / 8.0,         # Anscombe constant
    diffusion_power: int = 3,              # stronger emphasis on later steps
    verbose: bool = False,
    # legacy arguments (kept for compatibility, ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw single‑cell RNA‑seq count matrix using an enhanced
    MAGIC‑style pipeline.

    The algorithm works in the following order (the *reversed normalisation*
    order that is crucial for a good Poisson loss):

    1️⃣  Variance‑stabilising Anscombe transform (√(x+3/8)).
    2️⃣  Row‑wise library‑size normalisation **in the transformed space**
       (rows sum to one).
    3️⃣  Highly‑variable‑gene (HVG) selection.
    4️⃣  Cell‑cell graph construction (PCA → k‑NN → adaptive diffusion).
    5️⃣  Weighted diffusion (later steps dominate – power=`diffusion_power`).
    6️⃣  Truncated‑SVD low‑rank approximation of the *full* normalised matrix.
    7️⃣  Gene‑wise variance weighting to combine diffusion & low‑rank.
    8️⃣  Optional blending with the original normalised matrix
       (`blend_alpha` controls the mix).
    9️⃣  Re‑normalise rows, then reverse the Anscombe transform.
    1️⃣0️⃣  (Optional) column‑wise scaling to preserve original gene totals.
    1️⃣1️⃣  Conditional shrinkage of very small positive values
       (helps Poisson NLL).
    1️⃣2️⃣  Enforce non‑negativity and return a dense float matrix
       of the same shape as the input.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (sparse or dense).
    knn, t, n_pca, decay, knn_max, n_hvg, lowrank_k, blend_alpha,
    beta_shrink, shrink_thresh, scale_columns, column_scale_clip,
    sqrt_const, diffusion_power, random_state, n_jobs, verbose
        See doc‑strings of the corresponding internal helper functions.
        Reasonable defaults are chosen for a typical PBMC‑scale data set.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (still on the original count scale) matrix.
    """
    ##################################################################
    # 0️⃣  Basic checks, random state, defaults
    ##################################################################
    rnd = check_random_state(random_state)

    # Convert to a dense float array (no copy if already dense)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # Dynamic defaults that are known to work well on PBMC‑scale data
    # --------------------------------------------------------------
    if knn is None:
        knn = max(50, int(0.03 * n_cells))
    if t is None:
        t = 5
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t,
              "n_pca:", n_pca,
              "decay:", decay,
              "n_hvg:", n_hvg,
              "lowrank_k:", lowrank_k,
              "blend_alpha:", blend_alpha,
              "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh,
              "diffusion_power:", diffusion_power)

    ##################################################################
    # 1️⃣  Anscombe variance‑stabilising transform
    ##################################################################
    X_trans = _anscombe_transform(X_arr, const=sqrt_const)

    ##################################################################
    # 2️⃣  Row‑wise library‑size normalisation in transformed space
    #     (after this step each row sums to 1)
    ##################################################################
    X_norm, libsize_trans = scprep.normalize.library_size_normalize(
        X_trans,
        rescale=1.0,
        return_library_size=True,
    )   # X_norm.shape == X_arr.shape, rows sum to 1

    ##################################################################
    # 3️⃣  HVG selection (performed on the **normalised** space)
    ##################################################################
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # simple variance ranking fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] selected HVGs:", hvgs.size)

    X_graph = X_norm[:, hvgs]  # matrix used for graph construction only

    ##################################################################
    # 4️⃣  Build cell–cell graph (internally runs PCA if needed)
    ##################################################################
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
    diff_op = graph.diff_op      # sparse row‑stochastic transition matrix

    ##################################################################
    # 5️⃣  Diffuse the *full* normalised matrix (weighted averaging)
    ##################################################################
    diffused = _diffuse_weighted_average(
        X_norm,
        diff_op,
        n_iter=t,
        power=diffusion_power,
    )

    ##################################################################
    # 6️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    ##################################################################
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    ##################################################################
    # 7️⃣  Gene‑wise variance weighting to combine diffusion & low‑rank
    ##################################################################
    eps = 1e-12
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)
    # Weight low‑rank proportionally to its variance contribution
    weight_low = var_low / (var_low + var_diff + eps)          # (genes,)
    weight_low = weight_low[None, :]                           # broadcast to (1, genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    ##################################################################
    # 8️⃣  Re‑normalise rows (required before inverse Anscombe)
    ##################################################################
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    ##################################################################
    # 9️⃣  Optional blending with the original normalised matrix
    ##################################################################
    if blend_alpha < 1.0:
        combined_norm = (
            blend_alpha * combined_norm
            + (1.0 - blend_alpha) * X_norm
        )

    ##################################################################
    # 🔟  Inverse Anscombe transform and restore per‑cell library size
    ##################################################################
    # Note: after the transform we are back in the *raw count* scale,
    #       but still multiplied by the per‑cell library‑size factor
    #       computed on the transformed space.
    denoised = _inverse_anscombe(combined_norm, const=sqrt_const)
    denoised = denoised * libsize_trans[:, None]   # broadcast to rows

    ##################################################################
    # 1️⃣1️⃣  (Optional) column‑wise rescaling to preserve original gene totals
    ##################################################################
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)
        den_gene_sum = denoised.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        # Clip extreme scaling to avoid overly inflating noisy genes
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors[None, :]

    ##################################################################
    # 1️⃣2️⃣  Conditional shrinkage of very small positive values
    ##################################################################
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    ##################################################################
    # 1️⃣3️⃣  Numerical safety – enforce non‑negativity
    ##################################################################
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    ##################################################################
    # 1️⃣4️⃣  Return dense array (same shape as input)
    ##################################################################
    return denoised
