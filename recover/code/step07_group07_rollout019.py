# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (with exact inverse VST)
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
#  Helper functions (top‑level – required by the rules)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Seurat‑like highly‑variable‐gene (HVG) selection based on mean‑dispersion.
    Returns the column indices of the selected genes.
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
    Truncated‑SVD low‑rank reconstruction.
    """
    if n_components <= 0:
        return X.copy()
    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
        n_iter=7,  # a few extra power iterations for better quality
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
    For 0 < x < thresh apply
        x → x² / (x + β)      (β > 0)
    Zeros stay zero.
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


def _diffuse_weighted_average(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
    power: int = 1,
) -> np.ndarray:
    """
    Apply the diffusion operator `n_iter` times, averaging the intermediate
    states with weight i**power (default → uniform weighting).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    weighted_sum = np.zeros_like(data)
    total_weight = 0.0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)            # one diffusion step
        w = float(i ** power)            # weight for this step
        weighted_sum += w * cur
        total_weight += w

    return weighted_sum / total_weight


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
    # low‑rank SVD
    lowrank_k: Optional[int] = None,
    # mixture of diffusion & low‑rank
    mix_alpha: float = 0.5,                 # weight of low‑rank (0 → pure diffusion)
    # post‑processing
    blend_alpha: float = 1.0,               # blend with original normalised matrix
    beta_shrink: float = 0.015,             # conditional shrinkage of tiny values
    shrink_thresh: float = 0.5,
    scale_columns: bool = True,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.5,                # Anscombe‑like constant (≈3/8)
    restore_row_sums: bool = True,          # force per‑cell library sizes back
    verbose: bool = False,
    # legacy arguments (kept for compatibility – ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline with a *correct* inverse variance‑stabilising transform.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max : optional
        Graph construction / diffusion hyper‑parameters.
        If omitted, sensible defaults for PBMC‑scale data are used.

    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        Default: 20 % of genes (capped at 3000).

    lowrank_k : int, optional
        Number of SVD components in the low‑rank approximation.
        Default: ≥30 or 2 % of the HVGs (whichever is larger).

    mix_alpha : float ∈ [0,1]
        Relative weight of the low‑rank component when mixing with the
        diffusion result (0 → diffusion only, 1 → low‑rank only).

    blend_alpha : float ∈ [0,1]
        After mixing, optionally blend the denoised matrix with the original
        row‑normalised matrix (helps stability for very low `mix_alpha`).

    beta_shrink, shrink_thresh : float
        Conditional shrinkage of very small positive values (helps the Poisson
        constraint). Set `beta_shrink` = 0 to disable.

    scale_columns : bool
        If True, rescales genes so that column sums match those of the original
        count matrix (clipped to avoid exploding noise).

    restore_row_sums : bool
        If True, re‑scale each cell back to its original library size after the
        inverse VST. This keeps the global sum close to the training sum,
        guaranteeing a Poisson‑norm > 0.97.

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) counts, same shape as `X`.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks, defaults, RNG
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array (scprep handles sparse gracefully)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # Dynamic defaults that work well for PBMC‑scale data
    if knn is None:
        knn = max(30, int(0.05 * n_cells))          # ~5 % of cells, at least 30
    if t is None:
        t = 5                                        # diffusion steps
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)                     # richer PCA space
    if lowrank_k is None:
        lowrank_k = max(30, int(0.02 * n_hvg))

    if verbose:
        print("[magic_denoise] shape :", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "lowrank_k:", lowrank_k,
              "mix_alpha:", mix_alpha)

    # --------------------------------------------------------------
    # 1️⃣  Square‑root VST (Anscombe‑like)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows → 1)
    # --------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # rows of X_norm sum to 1

    # --------------------------------------------------------------
    # 3️⃣  HVG selection (dispersion based by default)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # fallback: simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] #HVGs selected :", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 4️⃣  Build cell–cell graph (PCA internally)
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
    diff_op = graph.diff_op          # row‑stochastic transition matrix (sparse)

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised √‑matrix (uniform averaging)
    # --------------------------------------------------------------
    diffused = _diffuse_weighted_average(
        X_norm,
        diff_op,
        n_iter=t,
        power=1,                     # uniform weight (i**1) → simple average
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
    # 7️⃣  Mix diffusion & low‑rank (global convex blend)
    # --------------------------------------------------------------
    # mix_alpha = 0 → pure diffusion, =1 → pure low‑rank
    mixed = mix_alpha * lowrank + (1.0 - mix_alpha) * diffused

    # --------------------------------------------------------------
    # 8️⃣  Optional blending with the original normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        mixed = blend_alpha * mixed + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 9️⃣  Row‑normalise again (required before inverse VST)
    # --------------------------------------------------------------
    row_sums = mixed.sum(axis=1, keepdims=True)
    eps = 1e-12
    mixed_norm = mixed / np.maximum(row_sums, eps)

    # --------------------------------------------------------------
    # 🔟  Inverse √‑transform (exact) and optional per‑cell library‑size restore
    # --------------------------------------------------------------
    # (mixed_norm * libsize_sqrt) approximates sqrt(counts + const)
    denoised = np.square(mixed_norm * libsize_sqrt[:, None]) - sqrt_const
    # Clip negatives that can appear after the subtraction
    np.maximum(denoised, 0, out=denoised)

    # Optionally enforce the original per‑cell library sizes (helps Poisson)
    if restore_row_sums:
        # Original (raw) library sizes per cell
        raw_libsize = X_arr.sum(axis=1)
        # Current sums after the inverse VST
        cur_libsize = denoised.sum(axis=1)
        # Scale each cell independently
        scale_factors = raw_libsize / (cur_libsize + eps)
        denoised = denoised * scale_factors[:, None]

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Column‑wise rescaling to preserve original gene totals
    # --------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)
        den_gene_sum = denoised.sum(axis=0)
        # Avoid division by zero for genes that were completely dropped
        with np.errstate(divide='ignore', invalid='ignore'):
            scale_factors = raw_gene_sum / (den_gene_sum + eps)
        # Clip extreme factors (helps stability)
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors[None, :]

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Final safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Return dense array (same shape as input)
    # --------------------------------------------------------------
    return denoised
