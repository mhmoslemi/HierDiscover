# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser
# --------------------------------------------------------------
#  Author:  OpenAI – 2024‑12‑10 (enhanced)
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
    """
    Simple Seurat‑like HVG selection based on mean‑dispersion.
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
    alpha: float = 0.6,
    max_iter: int = 6,
    tol: float = 1e-5,
) -> np.ndarray:
    """
    Random‑walk‑with‑restart diffusion (geometric series):
        Y ← (1‑α)·X + α·P·Y   until convergence or ``max_iter``.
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


def _preserve_gene_means(
    X_target: np.ndarray,
    X_reference: np.ndarray,
    clip: float = 5.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Scale columns of ``X_target`` so that column means match those of
    ``X_reference``.  Columns are then re‑normalised to unit row‑sums.
    """
    mu_ref = X_reference.mean(axis=0)
    mu_tar = X_target.mean(axis=0)
    scale = mu_ref / (mu_tar + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    X_target = X_target * scale[None, :]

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
    t: Optional[int] = None,                # retained for API compatibility only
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
    rwr_alpha: float = 0.6,
    rwr_max_iter: int = 6,
    # post‑processing
    blend_alpha: float = 0.6,
    beta_shrink: float = 0.10,
    shrink_thresh: float = 0.5,
    preserve_gene_means: bool = False,
    gene_mean_clip: float = 5.0,
    scale_columns: bool = False,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.375,   # Anscombe constant = 3/8
    verbose: bool = False,
    # legacy arguments (ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count data with a refined MAGIC‑style pipeline.

    The steps are (all operations are performed in the √‑stabilised space):

    1️⃣  √‑Anscombe transform.
    2️⃣  Row‑wise library‑size normalisation (rows → 1).
    3️⃣  HVG selection (used only for graph construction).
    4️⃣  Build a k‑NN graph (PCA‑pre‑processed).
    5️⃣  Random‑walk‑with‑restart diffusion (α ≈ 0.6, ≤ 6 iterations).
    6️⃣  Truncated‑SVD low‑rank reconstruction (≈ 50 components).
    7️⃣  Gene‑wise variance weighting to combine diffusion & low‑rank.
    8️⃣  (Optional) column‑wise gene‑mean preservation.
    9️⃣  Row normalisation.
    🔟  Blend with the original normalised matrix.
    1️⃣1️⃣ Inverse √‑transform and restore original per‑cell library sizes.
    1️⃣2️⃣ (Optional) aggressive shrinkage of tiny positive values.
    1️⃣3️⃣ Clip to non‑negative; return dense ``float64`` array.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw UMI counts (can be dense or sparse).
    knn, n_pca, decay, knn_max, lowrank_k, rwr_alpha, rwr_max_iter,
    blend_alpha, beta_shrink, shrink_thresh, preserve_gene_means,
    scale_columns, sqrt_const, verbose, random_state, n_jobs
        Hyper‑parameters – see the docstring above.
    **kwargs
        Unused – kept for forward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (non‑negative, ``float64``).
    """
    # ------------------------------------------------------------------
    #  0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # Dynamic defaults tuned for a typical PBMC set
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    if knn_max is None:
        knn_max = knn * 3
    if decay is None:
        decay = 0.5
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] params → knn:", knn,
              "n_pca:", n_pca,
              "lowrank_k:", lowrank_k,
              "rwr_alpha:", rwr_alpha,
              "blend_alpha:", blend_alpha)

    eps = 1e-12

    # ------------------------------------------------------------------
    #  1️⃣  √‑Anscombe (variance stabilising) transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    #  2️⃣  Row‑wise library‑size normalisation in √‑space (rows → 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # X_norm rows sum to 1; libsize_sqrt = Σ√(X + c) per cell

    # ------------------------------------------------------------------
    #  3️⃣  HVG selection – only used for graph construction
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # simple variance fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    #  4️⃣  Build cell‑cell graph (fast PCA internally)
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    #  5️⃣  Diffusion (random‑walk‑with‑restart)
    # ------------------------------------------------------------------
    diffused = _diffuse_random_walk_restart(
        X_norm,
        diff_op,
        alpha=rwr_alpha,
        max_iter=rwr_max_iter,
        tol=1e-5,
    )

    # ------------------------------------------------------------------
    #  6️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    #  7️⃣  Gene‑wise variance‑based merging of diffusion & low‑rank
    # ------------------------------------------------------------------
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)
    weight_low = var_low / (var_low + var_diff + eps)      # (genes,)
    weight_low = weight_low[None, :]                       # broadcast (1, genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # ------------------------------------------------------------------
    #  8️⃣  Optional gene‑mean preservation (skipped by default)
    # ------------------------------------------------------------------
    if preserve_gene_means:
        combined = _preserve_gene_means(
            combined,
            X_norm,
            clip=gene_mean_clip,
        )

    # ------------------------------------------------------------------
    #  9️⃣  Row normalisation (required before blending)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # ------------------------------------------------------------------
    # 🔟  Optional blending with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse √‑transform and restoration of per‑cell library size
    # ------------------------------------------------------------------
    # combined_norm lives in the *normalised* √‑space.
    denoised = np.square(combined_norm)                     # ≈ raw counts + const
    denoised = denoised * libsize_sqrt[:, None]            # undo the √‑normalisation

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Per‑cell library‑size re‑scaling (ensures global sum = train sum)
    # ------------------------------------------------------------------
    libsize_raw = X_arr.sum(axis=1)                         # original Σ UMI per cell
    cur_libsize = denoised.sum(axis=1) + eps
    scale_factors = libsize_raw / cur_libsize
    denoised = denoised * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Optional column‑wise scaling (disabled by default)
    # ------------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)
        den_gene_sum = denoised.sum(axis=0) + eps
        col_factor = raw_gene_sum / den_gene_sum
        col_factor = np.clip(col_factor, 1.0 / column_scale_clip, column_scale_clip)
        denoised = denoised * col_factor[None, :]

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
        print("[magic_denoise] finished – returning denoised matrix of shape",
              denoised.shape)

    # Return dense float64 array (same shape as input)
    return denoised.astype(np.float64, copy=False)
