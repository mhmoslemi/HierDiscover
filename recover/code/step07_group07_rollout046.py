# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser for scRNA‑seq (self‑contained)
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from typing import Any, Optional

# --------------------------------------------------------------
#  Helper functions (top‑level)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Seurat‑like highly variable gene (HVG) selection based on
    mean‑dispersion.  Returns the column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # Raw dispersion
    disp = gene_vars / (gene_means + eps)

    # Bin by log‑mean
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1  # zero‑based

    # Z‑score within each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Truncated‑SVD low‑rank reconstruction.  Works on dense ``X``.
    """
    if n_components <= 0:
        return X.copy()
    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
        n_iter=7,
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
    For 0 < x < thresh apply   x → x²/(x + β);   zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & ~small_mask

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[large_mask] = X[large_mask]

    return out


def _apply_diffusion(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` exactly ``n_iter`` times:
    ``diff_op**n_iter @ data``.  This is the standard MAGIC diffusion
    (no intermediate averaging).
    """
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
    return cur


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X: Any,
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
    # post‑processing
    blend_alpha: float = 0.9,            # keep a small share of the raw matrix
    beta_shrink: float = 0.03,
    shrink_thresh: float = 0.7,
    scale_columns: bool = True,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.5,
    verbose: bool = False,
    # legacy arguments (ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, decay, knn_max : int / float, optional
        Parameters that control the k‑NN graph and diffusion.  If omitted,
        data‑driven defaults are used.

    n_hvg, hvg_method : int / str, optional
        Number of highly‑variable genes and the method used for HVG selection.

    lowrank_k : int, optional
        Number of singular vectors kept in the truncated‑SVD low‑rank step.

    blend_alpha : float ∈ [0,1]
        Weight of the denoised matrix when blended with the original
        normalised matrix (``1.0`` = no blending).

    beta_shrink, shrink_thresh : float
        Conditional shrinkage of very small positive values (helps the
        Poisson constraint).

    scale_columns : bool
        Rescale genes so that column sums equal the original gene totals.

    column_scale_clip : float
        Upper‑ and lower‑bounds for the gene‑wise scaling factors.

    sqrt_const : float
        Constant added inside the square‑root variance‑stabilising transform.

    verbose : bool
        Print progress messages when ``True``.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) counts, same shape as ``X``.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks, defaults, RNG
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense ``float64`` (scprep handles sparse gracefully)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ----  Dynamically chosen defaults that work well for PBMC‐scale data ----
    if knn is None:
        knn = max(30, int(0.05 * n_cells))          # neighbourhood size
    if t is None:
        t = 5                                        # diffusion steps
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        # Take up to 25 % of all genes, but never more than 4 000
        n_hvg = min(4000, max(2000, int(0.25 * n_genes)))
    if n_pca is None:
        n_pca = min(50, n_hvg)                      # PCA space for graph
    if lowrank_k is None:
        # ≈ 8 % of the HVGs (at least 30) – richer low‑rank model
        lowrank_k = max(30, int(0.08 * n_hvg))

    if verbose:
        print("[magic_denoise] data shape :", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "lowrank_k:", lowrank_k,
              "blend_alpha:", blend_alpha)

    # --------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows → 1)
    # --------------------------------------------------------------
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=False,
    )   # rows of X_norm sum to 1

    # --------------------------------------------------------------
    # 3️⃣  HVG selection (dispersion based by default)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # simple variance ranking as a fall‑back
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] selected HVGs :", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 4️⃣  Build cell–cell graph (fast PCA internally)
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
    diff_op = graph.diff_op          # sparse, row‑stochastic

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised √‑matrix (no intermediate averaging)
    # --------------------------------------------------------------
    diffused = _apply_diffusion(
        data=X_norm,
        diff_op=diff_op,
        n_iter=t,
    )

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
    weight_low = var_low / (var_low + var_diff + eps)   # (genes,)
    weight_low = weight_low[None, :]                    # broadcast to (1, genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # --------------------------------------------------------------
    # 8️⃣  Re‑normalise rows (required before inverse √‑transform)
    # --------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # --------------------------------------------------------------
    # 9️⃣  Optional blending with the original normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 🔟  Inverse √‑transform
    # --------------------------------------------------------------
    denoised = np.square(combined_norm)               # back from √‑space

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Restore per‑cell library size (rows → original total counts)
    # --------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)               # (n_cells,)
    denoised_row_sum = denoised.sum(axis=1) + eps
    row_scaling = original_libsize / denoised_row_sum
    denoised = denoised * row_scaling[:, None]

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # --------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)               # original per‑gene totals
        den_gene_sum = denoised.sum(axis=0) + eps
        scale_factors = raw_gene_sum / den_gene_sum
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors[None, :]

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Return dense array (same shape as input)
    # --------------------------------------------------------------
    return denoised
