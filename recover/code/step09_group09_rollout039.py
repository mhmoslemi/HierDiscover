# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser – version 3
# --------------------------------------------------------------
#  Author:  OpenAI – 2026‑12‑10 (updated)
#  Dependencies: numpy, scipy, scikit‑learn, graphtools,
#                scprep, scanpy, anndata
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

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on the mean‑dispersion
    relationship.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    disp = gene_vars / (gene_means + eps)

    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1   # 0‑based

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
    Truncated‑SVD low‑rank reconstruction (randomised algorithm, 10 power
    iterations for a stable sub‑space estimate).
    """
    if n_components <= 0:
        return X.copy()
    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
        n_iter=10,
    )
    low = svd.fit_transform(X)
    return svd.inverse_transform(low)


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """
    Conditional shrinkage for very small positive entries (0 < x < thresh):
        x → x² / (x + β) .
    Zero stays zero. Vectorised, works in‑place when possible.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink region
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the rest unchanged
    out[large_mask] = X[large_mask]
    return out


def _preserve_gene_means(
    X_target: np.ndarray,
    X_reference: np.ndarray,
    clip: float = 5.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Scale columns of ``X_target`` so that column means match those of
    ``X_reference``.  Afterwards rows are re‑normalised to unit row‑sums.
    """
    mu_ref = X_reference.mean(axis=0)
    mu_tar = X_target.mean(axis=0)
    scale = mu_ref / (mu_tar + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    X_target = X_target * scale[None, :]

    # renormalise rows to sum to one (required before inverse transform)
    row_sums = X_target.sum(axis=1, keepdims=True)
    X_target = X_target / np.maximum(row_sums, eps)
    return X_target


def _diffuse_power(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_steps: int = 2,
) -> np.ndarray:
    """
    Simple power diffusion: Y ← (Pⁿ)·X where P is the row‑stochastic
    transition matrix.  ``n_steps`` is the diffusion length.
    """
    cur = data
    for _ in range(n_steps):
        cur = diff_op.dot(cur)          # sparse·dense → dense
    return cur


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
    This version is kept for compatibility but the default pipeline now
    uses ``_diffuse_power`` because it is more predictable and faster.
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


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    t: Optional[int] = None,                # diffusion length (power steps)
    n_pca: Optional[int] = None,
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    # low‑rank (SVD) approximation
    lowrank_k: Optional[int] = None,
    # post‑processing
    blend_alpha: float = 0.85,               # weight of the smoothed signal
    beta_shrink: float = 0.20,               # stronger shrinkage of tiny values
    shrink_thresh: float = 0.30,             # threshold for shrinkage
    scale_columns: bool = True,
    column_scale_clip: float = 5.0,
    preserve_gene_means: bool = True,
    gene_mean_clip: float = 5.0,
    transform: str = "log",                  # {"log", "sqrt"} – variance stabiliser
    sqrt_const: float = 0.5,                 # ignored for log transform
    verbose: bool = False,
    # legacy arguments (ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline.

    The algorithm works in a *reverse‑normalisation* regime:
        1. Apply a variance‑stabilising transform (log1p by default).
        2. Row‑normalise the transformed matrix (rows sum to 1).
        3. Diffuse + low‑rank reconstruction on the normalised space.
        4. Blend with the original normalised matrix.
        5. Invert the transform using the original per‑cell sum of the
           transformed values (exact reverse of step 1‑2).
        6. Optional column‑wise rescaling and aggressive shrinkage of tiny
           positive values.

    The resulting matrix has the same shape as the input and can be fed
    directly to the provided evaluation functions.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks and adaptive defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)   # dense float32
    n_cells, n_genes = X_arr.shape

    # Adaptive defaults
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    if t is None:
        t = 2                                 # diffusion length (power steps)
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)
    if lowrank_k is None:
        lowrank_k = max(30, int(0.03 * n_cells))

    if verbose:
        print("[magic_denoise] Data shape:", X_arr.shape)
        print("[magic_denoise] Params – knn:", knn,
              "n_pca:", n_pca,
              "lowrank_k:", lowrank_k,
              "t (diffusion steps):", t,
              "blend_alpha:", blend_alpha,
              "transform:", transform)

    # --------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (log1p or sqrt)
    # --------------------------------------------------------------
    eps = 1e-12
    if transform == "sqrt":
        # Classical Anscombe‑like √ transform (still available for compatibility)
        X_trans = np.sqrt(X_arr + sqrt_const).astype(np.float32)
        # per‑cell “library size” in transformed space (sum of sqrt‑values)
        libsize_trans = X_trans.sum(axis=1) + eps
        # inverse transform: (Z * L)² – sqrt_const
        def inv_transform(Z, L):
            return np.square(Z * L[:, None]) - sqrt_const
    else:   # default = "log"
        X_trans = np.log1p(X_arr).astype(np.float32)
        libsize_trans = X_trans.sum(axis=1) + eps          # sum of log1p per cell
        def inv_transform(Z, L):
            # Z rows sum to 1 → multiply by original log‑sum, then invert log1p
            return np.expm1(Z * L[:, None])

    # --------------------------------------------------------------
    # 2️⃣  Row‑normalisation in transformed space (rows sum to 1)
    # --------------------------------------------------------------
    X_norm = X_trans / libsize_trans[:, None]                # shape (cells, genes)

    # --------------------------------------------------------------
    # 3️⃣  HVG selection (used only for graph construction)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] #HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]          # HVG sub‑matrix for graph construction

    # --------------------------------------------------------------
    # 4️⃣  Build cell–cell graph (graphtools)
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
    diff_op = graph.diff_op          # sparse row‑stochastic matrix

    # --------------------------------------------------------------
    # 5️⃣  Diffusion (power‑walk of length t)
    # --------------------------------------------------------------
    diffused = _diffuse_power(
        X_norm,
        diff_op,
        n_steps=t,
    )

    # --------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation
    # --------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # --------------------------------------------------------------
    # 7️⃣  Gene‑wise weighting of diffusion vs. low‑rank
    # --------------------------------------------------------------
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)

    eps = 1e-12
    weight_low = var_low / (var_low + var_diff + eps)      # (genes,)
    weight_low = np.clip(weight_low, eps, 1.0 - eps)
    weight_low = weight_low[None, :]                       # broadcast to (1, genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # --------------------------------------------------------------
    # 8️⃣  Optional gene‑mean preservation (keeps global gene totals)
    # --------------------------------------------------------------
    if preserve_gene_means:
        combined = _preserve_gene_means(
            combined,
            X_norm,
            clip=gene_mean_clip,
        )

    # --------------------------------------------------------------
    # 9️⃣  Row‑normalise again (required before inverse transform)
    # --------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # --------------------------------------------------------------
    # 🔟  Blend with original normalised matrix (to avoid over‑smoothing)
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Inverse transform – back to raw‑count scale
    # --------------------------------------------------------------
    denoised = inv_transform(combined_norm, libsize_trans)

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Optional column‑wise rescaling (preserve total gene counts)
    # --------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)                # original gene totals
        den_gene_sum = denoised.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors[None, :]

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of tiny positive values
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Non‑negativity safeguard
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – returning matrix of shape",
              denoised.shape)

    # Return dense float64 – compatible with the evaluation utilities
    return denoised.astype(np.float64, copy=False)
