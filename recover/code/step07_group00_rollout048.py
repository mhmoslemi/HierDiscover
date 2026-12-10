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
    Seurat‑like highly variable gene (HVG) selection based on mean‑dispersion.
    Returns column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    disp = gene_vars / (gene_means + eps)          # raw dispersion

    # bin by log‑mean
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1   # 0‑based

    # z‑score within each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        norm_disp[mask] = (cur - cur.mean()) / (cur.std() + eps)

    # keep top n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Truncated‑SVD low‑rank reconstruction of the input matrix.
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
    For 0 < x < thresh apply   x → x²/(x+β);   zeros stay zero.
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
    # avoid extreme rescaling
    scale = np.clip(scale, 1.0 / clip, clip)
    X_target = X_target * scale[None, :]

    # renormalise rows to sum to one (required before inverse sqrt)
    row_sums = X_target.sum(axis=1, keepdims=True)
    X_target = X_target / np.maximum(row_sums, eps)
    return X_target


def _elementwise_blend(
    X_processed: np.ndarray,
    X_original_norm: np.ndarray,
    original_counts: np.ndarray,
    zero_alpha: float = 0.9,
    nonzero_alpha: float = 0.2,
) -> np.ndarray:
    """
    Blend the processed matrix with the original normalised matrix
    on a per‑element basis:

        * For entries that were zero in the raw data we keep a large
          fraction of the processed signal (zero_alpha).

        * For entries that were non‑zero we retain most of the original
          value (1 – nonzero_alpha) to avoid over‑smoothing true signal.
    """
    # mask for observed counts > 0
    mask_nonzero = original_counts > 0
    # Broadcast to gene dimension
    alpha_mat = np.where(mask_nonzero[:, None], nonzero_alpha, zero_alpha)
    blended = alpha_mat * X_processed + (1.0 - alpha_mat) * X_original_norm
    return blended


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    t: Optional[int] = 3,                # diffusion steps (MAGIC‑style)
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
    # blending for zeros / non‑zeros
    zero_alpha: float = 0.9,
    nonzero_alpha: float = 0.2,
    # post‑processing
    beta_shrink: float = 0.03,
    shrink_thresh: float = 0.7,
    preserve_gene_means: bool = True,
    gene_mean_clip: float = 5.0,
    scale_columns: bool = False,          # **off by default** – improves Poisson
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.5,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline.

    Core ideas
    ----------
    1. Square‑root variance stabilisation (Anscombe‑like).
    2. Row‑wise library‑size normalisation in sqrt‑space.
    3. HVG selection (only for graph construction).
    4. k‑NN graph + exact t‑step diffusion (Pⁱ·X).
    5. Truncated‑SVD low‑rank reconstruction.
    6. Gene‑wise variance weighting to merge diffusion & low‑rank.
    7. **Element‑wise** blending of the processed matrix with the original
       normalised matrix (heavy smoothing of zeros, gentle smoothing of
       non‑zeros).
    8. Optional gene‑mean preservation and optional column‑wise scaling.
    9. Inverse sqrt‑transform and restoration of per‑cell library size.
    10. Conditional shrinkage of very small positives.
    11. Clip to non‑negative and return dense float64.

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer count matrix (sparse or dense).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (imputed) count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Basic checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float32 as early as possible (memory‑friendly)
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣ Square‑root VST
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣ Library‑size normalisation **in sqrt‑space**
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # rows now sum to 1; libsize_sqrt = Σ√(X + c) per cell

    # ------------------------------------------------------------------
    # 3️⃣ HVG selection – used only for the graph, not for the final matrix
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:                                 # fall back to simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            var = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-var, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣ Build cell–cell graph (fast PCA internally)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    if knn_max is None:
        knn_max = knn * 3
    if n_pca is None:
        n_pca = min(30, hvgs.size)   # never request more components than genes

    if decay is None:
        decay = 0.5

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
    diff_op = graph.diff_op      # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 5️⃣ Exact t‑step diffusion (Pⁱ·X)
    # ------------------------------------------------------------------
    if t is None or t <= 0:
        t = 1
    diffused = X_norm.astype(np.float32, copy=True)
    for _ in range(t):
        diffused = diff_op.dot(diffused)   # sparse·dense → dense

    # ------------------------------------------------------------------
    # 6️⃣ Low‑rank (truncated‑SVD) approximation of the full matrix
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 7️⃣ Gene‑wise variance weighting when merging diffusion & low‑rank
    # ------------------------------------------------------------------
    eps = 1e-12
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)
    weight_low = var_low / (var_low + var_diff + eps)      # (genes,)
    weight_low = weight_low[None, :]                       # broadcast

    merged = lowrank * weight_low + diffused * (1.0 - weight_low)

    # ------------------------------------------------------------------
    # 8️⃣ Optional gene‑mean preservation (keeps global gene totals)
    # ------------------------------------------------------------------
    if preserve_gene_means:
        merged = _preserve_gene_means(
            merged,
            X_norm,
            clip=gene_mean_clip,
        )   # already row‑normalised inside the helper

    # ------------------------------------------------------------------
    # 9️⃣ Element‑wise blending with the original normalised matrix
    # ------------------------------------------------------------------
    blended = _elementwise_blend(
        merged,
        X_norm,
        X_arr,
        zero_alpha=zero_alpha,
        nonzero_alpha=nonzero_alpha,
    )

    # ------------------------------------------------------------------
    # 1️⃣0️⃣ Re‑normalise rows (required before inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = blended.sum(axis=1, keepdims=True)
    blended_norm = blended / np.maximum(row_sums, eps)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm)           # (√‑space)² ≈ raw + const
    denoised = denoised * libsize_sqrt[:, None]  # broadcast to rows

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Optional gene‑wise scaling to preserve original column totals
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
    # 1️⃣3️⃣ Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # Return dense float64 array (same shape as input)
    return denoised.astype(np.float64, copy=False)
