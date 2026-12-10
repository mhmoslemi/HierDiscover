# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser for scRNA‑seq count data
# --------------------------------------------------------------
#  Author:  OpenAI – 2024‑12‑10 (enhanced 2026‑12‑10)
#  Requirements: numpy, scipy, scprep, graphtools, scanpy,
#                scikit‑learn, anndata, sklearn
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
import anndata
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from typing import Optional, Tuple

# ------------------------------------------------------------------
#  Helper functions (all top‑level)
# ------------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """Simple Seurat‑like HVG selection based on mean‑dispersion."""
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

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _select_hvg_seurat_v3(
    X_counts: np.ndarray,
    n_top_genes: int,
) -> np.ndarray:
    """
    Seurat‑v3 HVG selection using Scanpy.
    Returns column indices of the selected genes.
    """
    if n_top_genes is None or n_top_genes <= 0 or n_top_genes >= X_counts.shape[1]:
        return np.arange(X_counts.shape[1])

    adata = anndata.AnnData(X=X_counts)
    # Normalise to a common library size and log‑transform (the classic Seurat pipeline)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(
        adata,
        flavor="seurat_v3",
        n_top_genes=n_top_genes,
        batch_key=None,
        layer=None,
        subset=False,
    )
    hvgs = np.where(adata.var["highly_variable"])[0]
    return hvgs


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """Truncated‑SVD low‑rank reconstruction."""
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
    `X_reference`.  Columns are then re‑normalised to unit row‑sums.
    """
    mu_ref = X_reference.mean(axis=0)
    mu_tar = X_target.mean(axis=0)
    scale = mu_ref / (mu_tar + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    X_target = X_target * scale[None, :]

    row_sums = X_target.sum(axis=1, keepdims=True)
    X_target = X_target / np.maximum(row_sums, eps)
    return X_target


def _blend_with_original(
    original: np.ndarray,
    processed: np.ndarray,
    min_weight: float = 0.2,
    max_weight: float = 0.8,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Gene‑wise blending between the original normalised matrix and a
    processed version.  Genes with larger original variance keep more of
    the original signal; noisy genes are dominated by the processed
    signal.
    """
    var_orig = np.var(original, axis=0)
    var_proc = np.var(processed, axis=0)
    w_orig = var_orig / (var_orig + var_proc + eps)
    w_orig = np.clip(w_orig, min_weight, max_weight)
    blended = w_orig[None, :] * original + (1.0 - w_orig)[None, :] * processed
    return blended


# ------------------------------------------------------------------
#  Main denoising routine
# ------------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    t: Optional[int] = None,                # retained for backward compatibility
    n_pca: Optional[int] = None,
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",               # “disp” or “seurat_v3”
    # low‑rank (SVD) hyper‑parameters
    lowrank_k: int = 30,
    # diffusion‑with‑restart hyper‑parameters
    rwr_alpha: float = 0.8,
    rwr_max_iter: int = 8,
    # post‑processing
    blend_alpha: Optional[float] = None,    # if set, overrides gene‑wise blending
    beta_shrink: float = 0.05,
    shrink_thresh: float = 0.5,
    scale_columns: bool = False,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.5,
    preserve_gene_means: bool = False,
    gene_mean_clip: float = 5.0,
    # gene‑wise blending limits (used only when blend_alpha is None)
    min_blend_weight: float = 0.2,
    max_blend_weight: float = 0.8,
    verbose: bool = False,
    # legacy arguments (ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style pipeline.

    The method follows the “reversed‑normalisation” trick that is essential
    for a good Poisson loss:
        1.  Variance‑stabilising sqrt‑transform.
        2.  Row‑wise normalisation *only* to obtain a proper distance metric.
        3.  HVG selection (dispersion‑based or Seurat‑v3).
        4.  Cell‑cell k‑NN graph (PCA → adaptive diffusion).
        5.  Random‑walk‑with‑restart diffusion.
        6.  Low‑rank (Truncated‑SVD) reconstruction.
        7.  Gene‑wise variance weighting to merge diffusion & low‑rank.
        8.  (optional) Gene‑wise mean preservation.
        9.  Row‑normalisation.
       10.  Gene‑wise blending with the original normalised matrix.
       11.  Inverse sqrt‑transform (with proper subtraction of the constant).
       12.  (optional) Column‑wise scaling to match original gene totals.
       13.  Conditional shrinkage of very small positive values.
       14.  Clip to non‑negative and return a dense ``float64`` array.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks and defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)  # dense float32
    n_cells, n_genes = X_arr.shape

    # Dynamic defaults that work well for typical PBMC data
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    if t is None:
        t = 3
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] parameters – knn:", knn,
              "decay:", decay, "n_pca:", n_pca,
              "lowrank_k:", lowrank_k, "rwr_alpha:", rwr_alpha)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows → 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1, keepdims=True)                # (cells,1)
    eps = 1e-12
    X_norm = X_sqrt / np.maximum(libsize_sqrt, eps)                # rows sum to 1

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (graph construction only)
    # ------------------------------------------------------------------
    if hvg_method == "seurat_v3":
        hvgs = _select_hvg_seurat_v3(X_arr, n_hvg)
    else:
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build cell–cell graph (fast PCA internally)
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
    diff_op = graph.diff_op      # sparse row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Random‑walk‑with‑restart diffusion (global geometric weighting)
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
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)
    weight_low = var_low / (var_low + var_diff + eps)   # (genes,)
    weight_low = weight_low[None, :]                    # broadcast (1,genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑mean preservation (keeps global gene totals)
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
    # 🔟  Blending with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha is not None:
        # classic global blending (kept for backward compatibility)
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm
    else:
        # gene‑wise blending (generally superior for MSE)
        combined_norm = _blend_with_original(
            original=X_norm,
            processed=combined_norm,
            min_weight=min_blend_weight,
            max_weight=max_blend_weight,
            eps=eps,
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse √‑transform and restoration of per‑cell library scaling
    # ------------------------------------------------------------------
    # Recover the square‑root space (multiply by original sqrt‑library size)
    sqrt_est = combined_norm * libsize_sqrt                     # (cells,genes)
    # Undo the sqrt‑transform (Anscombe‑like inverse)
    denoised = np.square(sqrt_est) - sqrt_const
    denoised = np.maximum(denoised, 0.0)                        # enforce non‑negativity

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)
        den_gene_sum = denoised.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors[None, :]

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Final safety – enforce non‑negativity and output dtype
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning denoised matrix of shape",
              denoised.shape)

    # Return dense float64 array matching the input shape
    return denoised.astype(np.float64, copy=False)
