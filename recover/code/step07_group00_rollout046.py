# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser
# --------------------------------------------------------------
#  Author:  OpenAI – 2024‑12‑10 (optimised for PBMC)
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


# --------------------------------------------------------------
#  Helper functions (top‑level)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """Seurat‑like highly‑variable‑gene selection (mean‑dispersion)."""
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
        nxt = diff_op.dot(cur)          # sparse·dense → dense
        nxt = alpha * nxt + const_part   # blend restart term
        if np.max(np.abs(nxt - cur)) < tol:
            cur = nxt
            break
        cur = nxt

    return cur.astype(np.float64, copy=False)


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    t: Optional[int] = None,                # retained for backward‑compatibility only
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
    # diffusion‑with‑restart hyper‑parameters
    rwr_alpha: float = 0.9,
    rwr_max_iter: int = 12,
    # post‑processing
    blend_alpha: float = 0.8,     # 0 → all original, 1 → all smoothed
    beta_shrink: float = 0.01,
    shrink_thresh: float = 0.5,
    scale_columns: bool = True,
    column_scale_clip: float = 2.0,
    sqrt_const: float = 0.5,
    preserve_gene_means: bool = False,
    gene_mean_clip: float = 5.0,
    verbose: bool = False,
    # legacy arguments (ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an optimised
    MAGIC‑style pipeline that respects the “reversed‑normalisation”
    ordering essential for a good Poisson loss.

    The steps are:
        1. √‑variance‑stabilisation.
        2. Row‑wise normalisation in √‑space.
        3. (Optional) HVG selection – by default *all* genes are used.
        4. Cell–cell k‑NN graph (PCA → adaptive graph).
        5. Random‑walk‑with‑restart diffusion.
        6. Truncated‑SVD low‑rank reconstruction.
        7. Gene‑wise variance weighting to merge diffusion & low‑rank.
        8. Optional gene‑mean preservation (disabled by default).
        9. Row re‑normalisation.
       10. Blend with the original normalised matrix.
       11. Inverse √‑transform and restore per‑cell library scaling.
       12. Optional column‑wise scaling to match original gene totals.
       13. Conditional shrinkage of very small positive values.
       14. Clip to non‑negative and return a dense ``float64`` array.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw count matrix (integers ≥ 0).  Can be sparse.
    knn, n_pca, decay, …
        Graph‑construction hyper‑parameters.  Reasonable defaults are
        inferred from the data size if ``None``.
    lowrank_k : int, default 50
        Number of SVD components for the low‑rank approximation.
    rwr_alpha, rwr_max_iter
        Random‑walk‑with‑restart diffusion strength.
    blend_alpha : float ∈[0,1]
        Weight of the smoothed matrix when blended with the original.
    beta_shrink, shrink_thresh
        Parameters of the conditional‐shrinkage step.
    scale_columns
        Whether to rescales genes so that column sums equal the original
        gene totals (helps keep global expression levels realistic).
    preserve_gene_means
        If True, column means of the smoothed matrix are forced to match
        those of the original normalised matrix before the final row‑
        normalisation.  Turning it off reduces an extra scaling step.
    random_state : int, RandomState or None
        Controls the randomness of the graph construction and SVD.
    verbose : bool
        Print basic progress messages.
    kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix (float64).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks and defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # --------------------------------------------------------------
    # 1️⃣  Load data (dense float32 for speed, keep original dtype)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1.5️⃣  Set data‑driven defaults (if the user did not supply any)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))          # a bit smaller than before
    if t is None:
        t = 3
    if decay is None:
        decay = 0.7
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        # ``None`` → use *all* genes for the graph (the diffusion itself
        # still works on the full matrix).  This removes the HVG bias.
        n_hvg = n_genes
    if n_pca is None:
        n_pca = min(50, max(15, n_hvg // 80))       # at least 15 PCs, up to 50

    if verbose:
        print("[magic_denoise] data shape :", X_arr.shape)
        print("[magic_denoise] params → knn:", knn,
              "decay:", decay, "n_pca:", n_pca,
              "lowrank_k:", lowrank_k, "rwr_alpha:", rwr_alpha)

    # ------------------------------------------------------------------
    # 2️⃣  √‑variance‑stabilising transformation (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)          # √(X + c)

    # ------------------------------------------------------------------
    # 3️⃣  Row‑wise library‑size normalisation in √‑space (rows → 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # each row now sums to 1

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection – used only for graph construction.
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:                         # fall‑back to variance ranking
        if n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG count:", hvgs.size)

    X_graph = X_norm[:, hvgs]                      # matrix for graph building

    # ------------------------------------------------------------------
    # 5️⃣  Build cell–cell graph (fast PCA internally)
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
    diff_op = graph.diff_op                       # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 6️⃣  Random‑walk‑with‑restart diffusion (global, geometric weighting)
    # ------------------------------------------------------------------
    diffused = _diffuse_random_walk_restart(
        X_norm,
        diff_op,
        alpha=rwr_alpha,
        max_iter=rwr_max_iter,
        tol=1e-5,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 8️⃣  Gene‑wise variance weighting when merging diffusion & low‑rank
    # ------------------------------------------------------------------
    eps = 1e-12
    var_low   = np.var(lowrank, axis=0)
    var_diff  = np.var(diffused, axis=0)
    weight_low = var_low / (var_low + var_diff + eps)   # (genes,)
    weight_low = weight_low[None, :]                    # broadcast to (1, genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # ------------------------------------------------------------------
    # 9️⃣  Optional gene‑mean preservation (usually not needed)
    # ------------------------------------------------------------------
    if preserve_gene_means:
        # Scale columns of `combined` so that column means match those of X_norm
        mu_ref = X_norm.mean(axis=0)
        mu_tar = combined.mean(axis=0)
        scale = mu_ref / (mu_tar + eps)
        scale = np.clip(scale, 1.0 / gene_mean_clip, gene_mean_clip)
        combined = combined * scale[None, :]

    # ------------------------------------------------------------------
    # 🔟  Row re‑normalisation (required before the inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Blend with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = (blend_alpha * combined_norm
                         + (1.0 - blend_alpha) * X_norm)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    # combined_norm lives in the *normalized* sqrt‑space.
    denoised = np.square(combined_norm)               # (√‑space)² ≈ X + c
    denoised = denoised * libsize_sqrt[:, None]       # return to raw‑count scale

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Optional gene‑wise rescaling to preserve original gene totals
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
    # 1️⃣4️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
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

    # Return a dense ``float64`` matrix – the evaluator expects a NumPy array.
    return denoised.astype(np.float64, copy=False)
