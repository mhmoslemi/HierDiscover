# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser for scRNA‑seq
# --------------------------------------------------------------
#  Author:  OpenAI (ChatGPT)
#  Date:    2026‑12‑10
# --------------------------------------------------------------

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.decomposition import TruncatedSVD
from sklearn.utils import check_random_state
from typing import Any, Optional

# --------------------------------------------------------------
#  Helper functions (all at top level – no closures / lambdas)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Highly‑variable‑gene (HVG) selection using a Seurat‑style
    mean‑dispersion approach.

    Parameters
    ----------
    X_norm : array‑like, shape (cells, genes)
        Library‑size normalised data (rows sum to one).
    n_hvg : int
        Number of genes to keep.  If ``n_hvg`` is ``None`` or
        larger than the number of columns, all genes are returned.
    n_bins : int, optional (default = 20)
        Number of bins for the log‑mean dispersion normalisation.

    Returns
    -------
    hvgs : ndarray, shape (n_hvg,)
        Column indices of the selected HVGs.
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

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Truncated‑SVD low‑rank reconstruction.  For ``n_components`` ≤ 0
    the input matrix is returned unchanged.
    """
    if n_components <= 0:
        return X.copy()
    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
        n_iter=7,               # a few extra power iterations improves quality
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
    Conditional shrinkage for tiny positive entries.
    For 0 < x < ``thresh`` the mapping  x → x²/(x + β)  is applied,
    zeros stay zero.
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


def _diffuse_fixed_steps(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` exactly ``n_iter`` times.
    The result after the last step is returned (no averaging over
    intermediate steps).  ``n_iter`` = 0 returns the original data.
    """
    if n_iter <= 0:
        return data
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
    blend_alpha: float = 1.0,
    beta_shrink: float = 0.03,
    shrink_thresh: float = 0.5,
    scale_columns: bool = True,
    column_scale_clip: float = 3.0,
    sqrt_const: float = 3.0 / 8.0,      # 0.375 – Anscombe‑type constant
    mix_weight: float = 0.6,            # bias toward the low‑rank component
    verbose: bool = False,
    # legacy arguments kept for API compatibility (ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined
    MAGIC‑style pipeline.

    The routine follows the workflow that has been shown to give
    the best Poisson scores in the benchmark:

    1.  **Anscombe‑type √‑transform** ( √(x + c) ) – variance stabilising.
    2.  **Row‑wise library‑size normalisation** in the transformed space.
    3.  **Highly‑variable‑gene (HVG) selection** (dispersion based).
    4.  **k‑NN graph construction** on the HVG‑subspace (via
        ``graphtools.Graph``).
    5.  **Diffusion** of the *full* normalised matrix for ``t`` steps.
    6.  **Low‑rank reconstruction** (Truncated‑SVD) of the same matrix.
    7.  **Gene‑wise mixture** of diffusion and low‑rank based on their
        relative variance (biased toward the low‑rank part by ``mix_weight``).
    8.  **Row re‑normalisation** and optional blending with the original
        normalised matrix.
    9.  **Inverse √‑transform** (square) *and* subtraction of the
        constant used in step 1.
    10. **Optional column‑wise rescaling** to preserve original gene
        totals (clipped to avoid exploding noise).
    11. **Conditional shrinkage** of very small positive values.
    12. **Non‑negativity enforcement**.

    Parameters
    ----------
    X : array‑like
        Raw integer counts (dense or sparse) – shape ``(n_cells, n_genes)``.
    knn, t, n_pca, decay, knn_max, n_hvg, lowrank_k, mix_weight, ...
        See description in the docstring; sensible defaults are provided.
    blend_alpha : float in [0, 1]
        Weight of the denoised matrix when blended with the original
        normalised matrix (``1.0`` → no blending).
    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny values.
    scale_columns :
        If ``True`` gene‑wise scaling is performed to keep original gene
        totals (highly recommended for Poisson‑loss stability).
    column_scale_clip :
        Upper‑ and lower‑bounds for the gene‑wise scaling factors.
    sqrt_const :
        Constant added before the √‑transform (default = 3/8, the
        classical Anscombe constant).
    verbose :
        Print progress information when ``True``.

    Returns
    -------
    denoised_X : np.ndarray, shape ``(n_cells, n_genes)``
        Denoised (non‑negative) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks, defaults and RNG
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to a dense ``float64`` array (scprep handles sparse gracefully)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------ defaults that work well for PBMC‐scale data ------------------
    if knn is None:
        knn = max(30, int(0.05 * n_cells))          # roughly 5 % of the cells
    if t is None:
        t = 3                                        # three diffusion steps (less oversmoothing)
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))      # up to 20 % of the genes
    if n_pca is None:
        n_pca = min(50, n_hvg)                      # enough components for a stable graph
    if lowrank_k is None:
        lowrank_k = max(30, int(0.02 * n_hvg))      # ~2 % of HVGs (minimum 30)

    # -------------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising √‑transform (Anscombe‑like)
    # -------------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # -------------------------------------------------------------------------
    # 2️⃣  Row‑wise library‑size normalisation in √‑space
    # -------------------------------------------------------------------------
    # rows of ``X_norm`` sum to 1; ``libsize_sqrt`` holds the original row sums
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # X_norm.shape == X_arr.shape, libsize_sqrt.shape == (n_cells,)

    # -------------------------------------------------------------------------
    # 3️⃣  HVG selection (dispersion based by default)
    # -------------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # fallback to simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG count :", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # -------------------------------------------------------------------------
    # 4️⃣  Build cell–cell graph (fast PCA inside graphtools)
    # -------------------------------------------------------------------------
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

    # -------------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised √‑matrix (exact t steps)
    # -------------------------------------------------------------------------
    diffused = _diffuse_fixed_steps(X_norm, diff_op, n_iter=t)

    # -------------------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # -------------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # -------------------------------------------------------------------------
    # 7️⃣  Gene‑wise variance‑based mixture of diffusion & low‑rank
    # -------------------------------------------------------------------------
    eps = 1e-12
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)

    # Raw variance weighting (adds a bias toward the low‑rank component)
    weight_low = var_low / (var_low + var_diff + eps)
    weight_low = mix_weight * weight_low + (1.0 - mix_weight) * (1.0 - weight_low)
    weight_low = weight_low[None, :]                 # broadcast to (1, n_genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # -------------------------------------------------------------------------
    # 8️⃣  Re‑normalise rows (required before inverse √‑transform)
    # -------------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # -------------------------------------------------------------------------
    # 9️⃣  Optional blending with the original normalised matrix
    # -------------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # -------------------------------------------------------------------------
    # 🔟  Inverse √‑transform and restore per‑cell library scaling
    # -------------------------------------------------------------------------
    # Restore the original (≈) library size in √‑space and undo the
    # Anscombe constant.
    sqrt_est = combined_norm * libsize_sqrt[:, None]      # back to √‑space
    denoised = np.square(sqrt_est) - sqrt_const           # undo the √‑transform
    np.maximum(denoised, 0, out=denoised)                # non‑negativity

    # -------------------------------------------------------------------------
    # 1️⃣1️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # -------------------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)                   # original per‑gene totals
        den_gene_sum = denoised.sum(axis=0) + eps
        scale_factors = raw_gene_sum / den_gene_sum
        # Clip extreme factors – prevents a few noisy genes from inflating the
        # entire matrix.
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors[None, :]

    # -------------------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of very small positive values
    # -------------------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # -------------------------------------------------------------------------
    # 1️⃣3️⃣  Numerical safety – enforce non‑negativity once more
    # -------------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Return dense array (same shape as the input)
    # --------------------------------------------------------------
    return denoised
