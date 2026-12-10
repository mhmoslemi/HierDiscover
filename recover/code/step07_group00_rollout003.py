# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser
# --------------------------------------------------------------
#  Author:  OpenAI – 2024‑12‑10 (rewritten)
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
from typing import Optional, Tuple


# ------------------------------------------------------------------
#  Helper functions (top‑level, reused in the final routine)
# ------------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Simple Seurat‑like highly‑variable‑gene (HVG) selection based on
    mean‑dispersion.  Returns the column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # raw dispersion
    disp = gene_vars / (gene_means + eps)

    # bin genes by log‑mean
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

    # z‑score dispersion within each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # keep top n_hvg genes (no sorting, just partition)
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


def _diffuse_random_walk_restart(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    alpha: float = 0.8,
    max_iter: int = 8,
    tol: float = 1e-5,
) -> np.ndarray:
    """
    Random‑walk‑with‑restart diffusion (geometric series):
        Y ← (1‑α)·X + α·P·Y   until convergence.
    Returns the steady‑state smoothed matrix.
    """
    cur = data.astype(np.float32, copy=True)
    const_part = (1.0 - alpha) * data

    for _ in range(max_iter):
        nxt = diff_op.dot(cur)
        nxt = alpha * nxt + const_part
        if np.max(np.abs(nxt - cur)) < tol:
            cur = nxt
            break
        cur = nxt

    return cur.astype(np.float64, copy=False)


def _preserve_gene_means(
    X_target: np.ndarray,
    X_reference: np.ndarray,
    clip: float = 5.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Scale columns of `X_target` so that column means match those of
    `X_reference`. Columns are then re‑normalised to unit row‑sums.
    """
    mu_ref = X_reference.mean(axis=0)
    mu_tar = X_target.mean(axis=0)
    scale = mu_ref / (mu_tar + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    X_target = X_target * scale[None, :]
    row_sums = X_target.sum(axis=1, keepdims=True)
    X_target = X_target / np.maximum(row_sums, eps)
    return X_target


# ------------------------------------------------------------------
#  Main denoising routine
# ------------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    n_pca: Optional[int] = None,
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    # low‑rank SVD
    lowrank_k: int = 30,
    # random‑walk‑with‑restart diffusion
    rwr_alpha: float = 0.9,
    rwr_max_iter: int = 10,
    # post‑processing
    blend_alpha: float = 0.9,
    beta_shrink: float = 0.03,
    shrink_thresh: float = 0.7,
    preserve_gene_means: bool = False,
    gene_mean_clip: float = 5.0,
    # variance‑stabilising transform
    sqrt_const: float = 0.5,
    # misc
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    # legacy arguments (silently ignored)
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style
    pipeline.  The algorithm follows the “reversed‑normalisation”
    recipe that is essential for a good Poisson loss:
        1. √‑variance‑stabilisation (Anscombe‑like).
        2. Row‑wise library‑size normalisation in √‑space.
        3. (Optional) HVG selection for graph construction.
        4. Cell‑cell k‑NN graph (optional PCA).
        5. Random‑walk‑with‑restart diffusion.
        6. Truncated‑SVD low‑rank approximation.
        7. Gene‑wise variance weighting to merge diffusion & low‑rank.
        8. (Optional) Column‑wise mean preservation.
        9. Row re‑normalisation.
       10. Blending with the original normalised matrix.
       11. **Correct inverse sqrt**: multiply by the original √‑library
           size *before* squaring and subtract the pseudo‑count.
       12. Conditional shrinkage of tiny positive values.
       13. Clip to non‑negative and return a dense ``float64`` matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense ``float32`` early (memory‑friendly)
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # Reasonable defaults for a typical PBMC data set
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] params → knn:", knn,
              "n_pca:", n_pca, "n_hvg:", n_hvg,
              "lowrank_k:", lowrank_k,
              "rwr_alpha:", rwr_alpha,
              "blend_alpha:", blend_alpha)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)          # shape (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣  Row‑wise library‑size normalisation in √‑space
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1, keepdims=True)          # (cells, 1)
    X_norm = X_sqrt / np.maximum(libsize_sqrt, 1e-12)         # rows sum to 1

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (for graph construction only)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # fall back to simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]  # only HVGs are used for the graph

    # ------------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (fast PCA internally)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn * 3,
        decay=0.5,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                     # sparse row‑stochastic matrix

    # ------------------------------------------------------------------
    # 5️⃣  Random‑walk‑with‑restart diffusion (global, geometric weighting)
    # ------------------------------------------------------------------
    diffused = _diffuse_random_walk_restart(
        X_norm,
        diff_op,
        alpha=rwr_alpha,
        max_iter=rwr_max_iter,
        tol=1e-5,
    )

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Gene‑wise variance weighting when merging diffusion & low‑rank
    # ------------------------------------------------------------------
    eps = 1e-12
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)
    weight_low = var_low / (var_low + var_diff + eps)            # (genes,)
    weight_low = weight_low[None, :]                             # broadcast to (1, genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # ------------------------------------------------------------------
    # 8️⃣  Optional preservation of column (gene) means
    # ------------------------------------------------------------------
    if preserve_gene_means:
        combined = _preserve_gene_means(combined, X_norm, clip=gene_mean_clip)

    # ------------------------------------------------------------------
    # 9️⃣  Re‑normalise rows (required before blending/inverse sqrt)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # ------------------------------------------------------------------
    # 🔟  Blend with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  **Inverse sqrt** – multiply by original √‑library size,
    #                square, and subtract the pseudo‑count.
    # ------------------------------------------------------------------
    # combined_norm rows sum to 1, same convention as X_norm.
    # Multiplying by libsize_sqrt restores the original sqrt‑scale.
    Y_sqrt = combined_norm * libsize_sqrt           # broadcasting (cells, 1)
    denoised = np.square(Y_sqrt) - sqrt_const      # now in raw‑count space

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # Return dense ``float64`` array with the same shape as the input
    return denoised.astype(np.float64, copy=False)
