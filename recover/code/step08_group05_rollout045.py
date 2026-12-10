# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (re‑implemented)
# --------------------------------------------------------------
#  Author:  OpenAI – 2024‑12‑10 (enhanced for lower MSE)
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
from typing import Optional, Any, Dict

# --------------------------------------------------------------
#  Helper functions (top‑level, no closures)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Simple Seurat‑like highly‑variable‑gene (HVG) selection based on
    mean‑dispersion.  Returns column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # Raw dispersion (variance / mean)
    disp = gene_vars / (gene_means + eps)

    # Bin genes by log‑mean
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1   # 0‑based

    # Z‑score dispersion inside each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # Return indices of the top‑n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Truncated‑SVD low‑rank reconstruction.
    The function works on dense `float32` matrices for speed.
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
    Random‑walk‑with‑restart diffusion:
        Y ← (1‑α)·X + α·P·Y   until convergence.
    Returns the steady‑state smoothed matrix.
    """
    cur = data.astype(np.float32, copy=True)
    const_part = (1.0 - alpha) * data

    for _ in range(max_iter):
        nxt = diff_op.dot(cur)                # sparse·dense → dense
        nxt = alpha * nxt + const_part
        if np.max(np.abs(nxt - cur)) < tol:
            cur = nxt
            break
        cur = nxt

    return cur.astype(np.float64, copy=False)


def _gene_dropout(
    X_norm: np.ndarray,
) -> np.ndarray:
    """
    Compute per‑gene dropout rates (fraction of zero entries) on a
    row‑normalised matrix.
    """
    zero_mask = X_norm == 0
    dropout = zero_mask.mean(axis=0)          # shape (genes,)
    return dropout.astype(np.float64)


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    t: Optional[int] = None,                # kept for backward compatibility
    n_pca: Optional[int] = None,
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    # low‑rank (SVD) hyper‑parameters
    lowrank_k: int = 100,
    # diffusion‑with‑restart hyper‑parameters
    rwr_alpha: float = 0.9,
    rwr_max_iter: int = 10,
    # post‑processing
    blend_alpha: float = 1.0,
    beta_shrink: float = 0.03,
    shrink_thresh: float = 0.5,
    scale_columns: bool = False,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.0,
    preserve_gene_means: bool = False,
    gene_mean_clip: float = 5.0,
    verbose: bool = False,
    # legacy arguments (ignored but kept for compatibility)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline that (i) applies a variance‑stabilising square‑root transform,
    (ii) builds a k‑NN graph in a low‑dimensional PCA space,
    (iii) performs random‑walk‑with‑restart diffusion,
    (iv) adds a low‑rank SVD reconstruction,
    (v) merges the two reconstructions with a simple variance‑based
        gene‑wise weighting,
    (vi) restores the original count scale **with a mathematically correct
        inverse transform**, and
    (vii) optionally shrinks tiny positive entries.

    All heavy operations are performed in ``float32`` for speed; the final
    matrix is returned as ``float64`` to avoid loss of precision downstream.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks and defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert input (sparse or dense) to dense ``float32`` – PBMC fits easily
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # Dynamic defaults that work well for typical PBMC data
    if knn is None:
        knn = max(30, int(0.05 * n_cells))          # slightly denser graph
    if t is None:
        t = 3                                        # retained for compatibility
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "decay:", decay, "n_pca:", n_pca,
              "lowrank_k:", lowrank_k, "rwr_alpha:", rwr_alpha)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like, but without a constant)
    # ------------------------------------------------------------------
    # Adding a constant before the square‑root (as the original code did) creates
    # a systematic bias.  Here we keep the pure sqrt, which is already
    # variance‑stabilising for Poisson data.
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣  Row‑wise library‑size normalisation in √‑space (rows → 1)
    # ------------------------------------------------------------------
    # ``library_size_normalize`` returns a row‑normalised matrix (rows sum to 1)
    # and the original per‑cell library size (here: sum of sqrt‑values).
    try:
        # Newer scprep signature
        X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
            X_sqrt,
            target_sum=1.0,
            return_library_size=True,
        )
    except TypeError:
        # Older signature used ``rescale`` – fall back to that
        X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
            X_sqrt,
            rescale=1.0,
            return_library_size=True,
        )
    # Guard against potential all‑zero rows (very rare, but safer)
    zero_lib = libsize_sqrt == 0
    if np.any(zero_lib):
        libsize_sqrt[zero_lib] = 1e-12
        X_norm[zero_lib, :] = 0.0

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (used only for graph construction)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # Simple variance ranking fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] #HVGs selected:", hvgs.size)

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
    diff_op = graph.diff_op          # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Random‑walk‑with‑restart diffusion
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
    # 7️⃣  Gene‑wise variance weighting of diffusion vs. low‑rank
    # ------------------------------------------------------------------
    eps = 1e-12
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)

    # Pure variance‑based weight (no extra dropout modulation)
    weight_low = var_low / (var_low + var_diff + eps)        # (genes,)
    weight_low = np.clip(weight_low, eps, 1.0 - eps)
    weight_low = weight_low[None, :]                         # shape (1, genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑wise mean preservation (disabled by default)
    # ------------------------------------------------------------------
    if preserve_gene_means:
        # Scale columns so that column means match those of the original X_norm
        mu_ref = X_norm.mean(axis=0)
        mu_tar = combined.mean(axis=0)
        scale = mu_ref / (mu_tar + eps)
        scale = np.clip(scale, 1.0 / gene_mean_clip, gene_mean_clip)
        combined = combined * scale[None, :]

        # Re‑normalise rows to sum to one (required before inverse √‑transform)
        row_sums = combined.sum(axis=1, keepdims=True)
        combined = combined / np.maximum(row_sums, eps)

    # ------------------------------------------------------------------
    # 9️⃣  Row‑normalise again (ensures each cell sums to 1 before the inverse transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # ------------------------------------------------------------------
    # 🔟  Optional blending with the original normalised matrix
    # ------------------------------------------------------------------
    # ``blend_alpha`` set to 1.0 in the default configuration – we keep the
    # argument for backward compatibility.
    if blend_alpha < 1.0:
        combined_norm = (
            blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  **Correct** inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    #   X_sqrt_est = combined_norm * libsize_sqrt[:, None]
    #   X_hat      = X_sqrt_est**2  – sqrt_const
    #   (if sqrt_const==0 this is just the square)
    denoised = (combined_norm * libsize_sqrt[:, None]) ** 2
    if sqrt_const > 0.0:
        denoised -= sqrt_const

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
    # 1️⃣4️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # Return dense float64 array of the same shape as the input
    return denoised.astype(np.float64, copy=False)
