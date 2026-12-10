# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑tuned, dual‑transform)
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
#  Helper functions (must stay at top level)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion.
    Returns the column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    disp = gene_vars / (gene_means + eps)

    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(),
                            log_means.max(),
                            n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1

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
        n_iter=7,          # fewer power iterations → fast but still accurate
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
    For 0 < x < thresh apply x → x²/(x + β); zeros stay zero.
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
    weight_decay: Optional[float] = None,
) -> np.ndarray:
    """
    Apply the diffusion operator `n_iter` times and compute a weighted
    average of the intermediate states.

    *If* ``weight_decay`` is supplied, geometric weights
        w_i = weight_decay**(i‑1)   (i=1…n_iter)
    *else* polynomial weights w_i = i**power (the original MAGIC behaviour).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    weighted_sum = np.zeros_like(data)
    total_weight = 0.0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)          # one diffusion step

        if weight_decay is not None:
            w = float(weight_decay ** (i - 1))
        else:
            w = float(i ** power)

        weighted_sum += w * cur
        total_weight += w

    return weighted_sum / total_weight


def _invert_sqrt_transform(X_norm: np.ndarray, libsize: np.ndarray) -> np.ndarray:
    """Undo the √‑VST and the per‑cell library‑size normalisation."""
    return np.square(X_norm) * libsize[:, None]


def _invert_log_transform(X_norm: np.ndarray, libsize: np.ndarray) -> np.ndarray:
    """Undo the log₁₊‑transform and the per‑cell library‑size normalisation."""
    return np.expm1(X_norm * libsize[:, None])


def _mask_mix_original(
    combined_norm: np.ndarray,
    X_norm: np.ndarray,
    orig_counts: np.ndarray,
    orig_alpha: float,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Preserve a fraction (orig_alpha) of the *observed* (non‑zero) entries
    from the original normalised matrix ``X_norm``.  The mask is derived
    from the raw integer matrix ``orig_counts``.
    """
    if orig_alpha <= 0.0:
        return combined_norm

    mask = (orig_counts > 0).astype(np.float64)

    mixed = combined_norm * (1.0 - mask * orig_alpha) + X_norm * (mask * orig_alpha)

    row_sums = mixed.sum(axis=1, keepdims=True)
    mixed /= np.maximum(row_sums, eps)

    return mixed


def _scale_rows_to_original_library(
    X: np.ndarray,
    target_libsize: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Scale each cell (row) so that its total count equals the original
    library size (i.e. sum of raw counts for that cell).  This keeps the
    per‑cell composition while restoring the original total‑count distribution.
    """
    row_sum = X.sum(axis=1, keepdims=True)
    factor = target_libsize[:, None] / (row_sum + eps)
    return X * factor


def _scale_columns_to_original_gene_sum(
    X: np.ndarray,
    raw_gene_sum: np.ndarray,
    clip: float = 5.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Rescale each gene (column) so that its total matches the original
    gene‑wise sum, with clipping to avoid extreme amplification of noise.
    """
    den_gene_sum = X.sum(axis=0)
    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)
    return X * scale_factors[None, :]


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
    blend_alpha: float = 0.98,          # slight blend with the raw normalised matrix
    beta_shrink: float = 0.02,
    shrink_thresh: float = 0.5,
    scale_columns: bool = True,
    column_scale_clip: float = 3.0,
    sqrt_const: float = 0.5,
    # transformation choices
    transform: str = "sqrt",               # kept for API compatibility – both transforms are always computed
    log_alpha: float = 0.30,               # weight of the log‑based diffusion path
    diff_weight_decay: Optional[float] = None,
    # NEW: preserve a fraction of the original observed entries
    orig_alpha: float = 0.10,
    # misc
    verbose: bool = False,
    # legacy arguments (kept for API compatibility, ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq counts with an enhanced MAGIC‑style pipeline.
    The implementation now runs **both** a √‑VST and a log‑VST diffusion,
    blends them, rescales rows to the original library size and (optionally)
    rescales genes to the original gene totals.  All hyper‑parameters have
    PBMC‑friendly defaults but can be overridden.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks, defaults, RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float matrix (scprep handles sparse gracefully)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # Adaptive defaults (PBMC‑tuned)
    # --------------------------------------------------------------
    if knn is None:
        knn = max(30, int(np.sqrt(n_cells)))
    if t is None:
        t = min(8, max(4, int(np.log2(max(3, n_cells)))))
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.28 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if lowrank_k is None:
        lowrank_k = max(50, int(0.025 * n_hvg))

    if diff_weight_decay is None and t > 6:
        diff_weight_decay = 0.85

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca,
              "n_hvg:", n_hvg, "lowrank_k:", lowrank_k,
              "log_alpha:", log_alpha, "orig_alpha:", orig_alpha)

    # ------------------------------------------------------------------
    # 1️⃣  Library size & transformations (√‑VST and log‑VST)
    # ------------------------------------------------------------------
    # original per‑cell library size (raw counts)
    raw_libsize = X_arr.sum(axis=1)

    # √‑VST
    X_sqrt = np.sqrt(X_arr + sqrt_const)
    libsize_sqrt = X_sqrt.sum(axis=1)                       # per‑cell “library” after √‑VST
    X_norm_sqrt = X_sqrt / libsize_sqrt[:, None]           # rows sum to 1

    # log‑VST
    X_log = np.log1p(X_arr)
    libsize_log = X_log.sum(axis=1)
    X_norm_log = X_log / libsize_log[:, None]

    # ------------------------------------------------------------------
    # 2️⃣  HVG selection (genes used for graph construction only)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm_sqrt, n_hvg)
    else:
        # fallback – variance based
        if n_hvg is None or n_hvg >= X_norm_sqrt.shape[1]:
            hvgs = np.arange(X_norm_sqrt.shape[1])
        else:
            variances = np.var(X_norm_sqrt, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected :", hvgs.size)

    X_graph = X_norm_sqrt[:, hvgs]          # HVG matrix (√‑VST) fed to the graph constructor

    # ------------------------------------------------------------------
    # 3️⃣  Build cell–cell graph (once, reused for both transforms)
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
    diff_op = graph.diff_op          # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 4️⃣  √‑VST diffusion & low‑rank approximation
    # ------------------------------------------------------------------
    diffused_sqrt = _diffuse_weighted_average(
        X_norm_sqrt,
        diff_op,
        n_iter=t,
        power=1,
        weight_decay=diff_weight_decay,
    )
    lowrank_sqrt = _lowrank_approximation(
        X_norm_sqrt,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 5️⃣  Gene‑wise variance weighting (√‑VST)
    # ------------------------------------------------------------------
    eps = 1e-12
    var_low_sqrt = np.var(lowrank_sqrt, axis=0)
    var_diff_sqrt = np.var(diffused_sqrt, axis=0)
    weight_low_sqrt = var_low_sqrt / (var_low_sqrt + var_diff_sqrt + eps)   # (genes,)
    weight_low_sqrt = weight_low_sqrt[None, :]                            # broadcast

    combined_sqrt = lowrank_sqrt * weight_low_sqrt + diffused_sqrt * (1.0 - weight_low_sqrt)

    # ------------------------------------------------------------------
    # 6️⃣  Row‑normalise & mix a fraction of original observed entries
    # ------------------------------------------------------------------
    row_sums_sqrt = combined_sqrt.sum(axis=1, keepdims=True)
    combined_norm_sqrt = combined_sqrt / np.maximum(row_sums_sqrt, eps)

    combined_norm_sqrt = _mask_mix_original(
        combined_norm_sqrt,
        X_norm_sqrt,
        X_arr,
        orig_alpha=orig_alpha,
        eps=eps,
    )

    # ------------------------------------------------------------------
    # 7️⃣  (Optional) blend with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm_sqrt = blend_alpha * combined_norm_sqrt + (1.0 - blend_alpha) * X_norm_sqrt

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform → back‑to‑count space
    # ------------------------------------------------------------------
    denoised_sqrt = _invert_sqrt_transform(combined_norm_sqrt, libsize_sqrt)

    # ------------------------------------------------------------------
    # 9️⃣  Log‑VST diffusion & low‑rank approximation (second path)
    # ------------------------------------------------------------------
    if log_alpha > 0.0:
        diffused_log = _diffuse_weighted_average(
            X_norm_log,
            diff_op,
            n_iter=t,
            power=1,
            weight_decay=diff_weight_decay,
        )
        lowrank_log = _lowrank_approximation(
            X_norm_log,
            n_components=lowrank_k,
            random_state=random_state,
        )
        var_low_log = np.var(lowrank_log, axis=0)
        var_diff_log = np.var(diffused_log, axis=0)
        weight_low_log = var_low_log / (var_low_log + var_diff_log + eps)
        weight_low_log = weight_low_log[None, :]

        combined_log = lowrank_log * weight_low_log + diffused_log * (1.0 - weight_low_log)

        # row‑normalise
        row_sums_log = combined_log.sum(axis=1, keepdims=True)
        combined_norm_log = combined_log / np.maximum(row_sums_log, eps)

        if blend_alpha < 1.0:
            combined_norm_log = blend_alpha * combined_norm_log + (1.0 - blend_alpha) * X_norm_log

        denoised_log = _invert_log_transform(combined_norm_log, libsize_log)

        # ------------------------------------------------------------------
        # 🔟  Blend the two count‑space outputs (√‑VST & log‑VST)
        # ------------------------------------------------------------------
        denoised = (1.0 - log_alpha) * denoised_sqrt + log_alpha * denoised_log
    else:
        denoised = denoised_sqrt

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Rescale rows to the original library size (helps the Poisson loss)
    # ------------------------------------------------------------------
    denoised = _scale_rows_to_original_library(denoised, raw_libsize)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)                # original per‑gene totals
        denoised = _scale_columns_to_original_gene_sum(
            denoised,
            raw_gene_sum,
            clip=column_scale_clip,
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small positive values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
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
        print("[magic_denoise] finished – returning shape", denoised.shape)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Return dense array (same shape as input)
    # ------------------------------------------------------------------
    return denoised
