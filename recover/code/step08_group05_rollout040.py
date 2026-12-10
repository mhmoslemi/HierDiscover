# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (pbmc benchmark)
# --------------------------------------------------------------
#  Author:  OpenAI – 2024‑12‑10 (refactored for lower MSE)
#  Requirements: numpy, scipy, scprep, graphtools, scanpy,
#                scikit‑learn, anndata, sklearn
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
#  Helper functions (must be top‑level)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Simple Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion.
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
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

    # z‑score within each bin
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
    Truncated‑SVD low‑rank reconstruction.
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


def _diffuse_power(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    t: int = 3,
) -> np.ndarray:
    """
    Apply diffusion operator `diff_op` exactly `t` times:
        X → diff_op·X → diff_op·(diff_op·X) … (t steps)
    """
    cur = data.astype(np.float32, copy=False)
    for _ in range(t):
        cur = diff_op.dot(cur)
    return cur.astype(np.float64, copy=False)


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """
    For 0 < x < thresh apply   x → x²/(x+β);   zeros stay zero.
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


def _gene_dropout(X_norm: np.ndarray) -> np.ndarray:
    """
    Compute per‑gene dropout rates (fraction of zero entries) on a
    row‑normalised matrix (rows sum to 1).
    """
    zero_mask = X_norm == 0
    dropout = zero_mask.mean(axis=0)  # shape (genes,)
    return dropout.astype(np.float64)


def _preserve_gene_means(
    X_target: np.ndarray,
    X_reference: np.ndarray,
    clip: float = 5.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Scale columns of `X_target` so that column means match those of
    `X_reference`.  Columns are then re‑normalised to unit row‑sums.
    """
    mu_ref = X_reference.mean(axis=0)
    mu_tar = X_target.mean(axis=0)
    scale = mu_ref / (mu_tar + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    X_target = X_target * scale[None, :]

    # renormalise rows to sum to one (required before inverse sqrt)
    row_sums = X_target.sum(axis=1, keepdims=True)
    X_target = X_target / np.maximum(row_sums, eps)
    return X_target


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    t: int = 3,                                 # diffusion steps
    n_pca: Optional[int] = None,
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    # low‑rank SVD
    lowrank_k: int = 0,                         # 0 → disabled (diffusion‑only)
    # post‑processing
    blend_alpha: float = 0.90,                  # weight of diffusion‑only result
    beta_shrink: float = 0.025,
    shrink_thresh: float = 0.5,
    preserve_gene_means: bool = False,
    gene_mean_clip: float = 5.0,
    scale_columns: bool = False,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.5,
    verbose: bool = False,
    # legacy arguments (ignored)
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style
    pipeline that respects the “reversed normalisation” trick
    (smooth before normalising).  The algorithm proceeds as follows:

    1.  Variance‑stabilising √‑transform (Anscombe‑like).
    2.  Row‑sum normalisation in √‑space (each cell → sum = 1).
    3.  HVG selection (dispersion‑based by default) for graph construction.
    4.  Build a k‑NN graph in a low‑dimensional PCA space.
    5.  Diffuse the normalised matrix `t` steps on the graph.
    6.  (Optional) Low‑rank SVD reconstruction and per‑gene weighting.
    7.  (Optional) Preserve gene‑wise means.
    8.  Row‑normalise again, blend with the original normalised matrix.
    9.  Inverse √‑transform and rescale to the original cell‑wise library size.
    10. Optional column‑wise scaling and conditional shrinkage of tiny positives.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks and defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert input (sparse/dense) to a dense float32 matrix –‐ memory‑friendly
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape
    eps = 1e-12

    # Dynamic defaults tuned for a typical PBMC data set
    if knn is None:
        knn = max(30, int(0.03 * n_cells))            # ~3 % of cells
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        # take up to 30 % of genes but never more than 5000
        n_hvg = min(5000, max(1000, int(0.30 * n_genes)))
    if n_pca is None:
        n_pca = min(50, n_hvg)                        # keep PCA modest

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] params → knn:", knn, "t:", t,
              "n_pca:", n_pca, "lowrank_k:", lowrank_k)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣  Row‑normalisation in √‑space (rows → 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1, keepdims=True)            # (cells,1)
    X_norm = X_sqrt / np.maximum(libsize_sqrt, eps)            # rows sum to 1

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (graph construction only)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # fallback: variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] #HVGs used for graph:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (fast PCA internally)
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
    diff_op = graph.diff_op                       # (cells, cells) sparse, row‑stochastic

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion (t power‑steps)
    # ------------------------------------------------------------------
    diffused = _diffuse_power(X_norm, diff_op, t=t)

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank approximation (optional)
    # ------------------------------------------------------------------
    if lowrank_k > 0:
        lowrank = _lowrank_approximation(
            X_norm,
            n_components=lowrank_k,
            random_state=random_state,
        )
        # ------------------------------------------------------------------
        # 7️⃣  Gene‑wise weighting of diffusion vs. low‑rank (dropout‑aware)
        # ------------------------------------------------------------------
        var_low = np.var(lowrank, axis=0)
        var_diff = np.var(diffused, axis=0)

        base_weight = var_low / (var_low + var_diff + eps)          # (genes,)

        dropout_rate = _gene_dropout(X_norm)                       # (genes,)
        weight_low = base_weight * (1.0 - dropout_rate)            # discount low‑rank for high dropout
        weight_low = np.clip(weight_low, eps, 1.0 - eps)
        weight_low = weight_low[None, :]                           # shape (1, genes)

        combined = lowrank * weight_low + diffused * (1.0 - weight_low)
    else:
        combined = diffused

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑mean preservation (keeps global totals)
    # ------------------------------------------------------------------
    if preserve_gene_means:
        combined = _preserve_gene_means(
            combined,
            X_norm,
            clip=gene_mean_clip,
        )

    # ------------------------------------------------------------------
    # 9️⃣  Re‑normalise rows (required before inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # ------------------------------------------------------------------
    # 🔟  Blending with the original normalised matrix (tunes smoothness)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    # After row‑normalisation the matrix lives in √‑space (∑=1 per cell).
    # Squaring returns us (approximately) to raw counts + const.
    denoised = np.square(combined_norm)                 # (cells, genes)
    denoised = denoised * libsize_sqrt                  # broadcast back to original library size

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional gene‑wise rescaling to match original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)               # original totals per gene
        den_gene_sum = denoised.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors[None, :]

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small positive entries
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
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

    # Return dense float64 array (the evaluator expects numpy array)
    return denoised.astype(np.float64, copy=False)
