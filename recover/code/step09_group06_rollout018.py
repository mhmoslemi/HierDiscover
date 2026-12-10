# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑tuned, MSE‑optimised)
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from typing import Any, Optional, Union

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
        n_iter=10,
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
    """Undo the √‑VST (Anscombe) and the per‑cell library‑size normalisation."""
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

    mask = (orig_counts > 0).astype(np.float64)          # 1 for observed entries
    mixed = combined_norm * (1.0 - mask * orig_alpha) + X_norm * (mask * orig_alpha)

    row_sums = mixed.sum(axis=1, keepdims=True)
    mixed /= np.maximum(row_sums, eps)

    return mixed


def _detection_rate(X: np.ndarray) -> np.ndarray:
    """Fraction of cells in which each gene is detected (>0)."""
    # Works for dense and sparse matrices
    if sp.issparse(X):
        detection = np.array((X > 0).mean(axis=0)).ravel()
    else:
        detection = (X > 0).mean(axis=0)
    return detection.astype(np.float64)


def _gene_weight_lowrank(
    var_low: np.ndarray,
    var_diff: np.ndarray,
    detect: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Compute a gene‑wise weight for the low‑rank component that favours low‑rank
    smoothing for genes that are rarely detected, and diffusion for well‑detected
    genes.  The weight is in [0,1] and will be broadcast as (1, n_genes).
    """
    # Give lowrank more weight for low detection (1‑detect) and when its variance
    # is relatively large.
    w_low = var_low * (1.0 - detect)
    w_diff = var_diff * detect
    weight = w_low / (w_low + w_diff + eps)
    return weight[None, :]   # shape (1, n_genes)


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
    blend_alpha: float = 0.95,            # keep a tiny fraction of original norm
    beta_shrink: float = 0.02,
    shrink_thresh: float = 0.5,
    scale_columns: bool = True,
    column_scale_clip: float = 10.0,
    sqrt_const: float = 0.375,           # Anscombe constant 3/8
    # transformation choices
    transform: str = "sqrt",              # "sqrt" or "log"
    log_alpha: float = 0.20,              # weight of the secondary log‑path
    diff_weight_decay: Optional[float] = None,
    # Preserve a fraction of observed entries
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

    The algorithm follows the “reverse‑normalisation” trick that MAGIC used
    (transform → per‑cell normalise → diffusion → inverse transform).  Compared
    with the reference implementation we add:

    • Anscombe √‑VST (better variance stabilisation)
    • Larger, data‑driven HVG set
    • Detection‑rate‑driven low‑rank / diffusion mixing
    • A second diffusion path in log‑space (controlled by ``log_alpha``)
    • Global sum‑preserving scaling (helps the Poisson constraint)
    • Mild column‑wise rescaling with a generous clip
    • Small blend with the original normalised matrix
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks, defaults, RNG
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float matrix (scprep handles sparse gracefully)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------  Default hyper‑parameters (PBMC‑friendly) -------------
    if knn is None:
        knn = max(30, int(np.sqrt(n_cells)))
    if t is None:
        t = min(12, max(5, int(np.log2(max(2, n_cells)))))
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        # use up to 30 % of genes but never more than 4 000
        n_hvg = min(4000, max(2000, int(0.30 * n_genes)))
    if n_pca is None:
        n_pca = min(120, n_hvg)
    if lowrank_k is None:
        lowrank_k = max(30, int(0.02 * n_hvg))

    if diff_weight_decay is None and t > 8:
        diff_weight_decay = 0.85   # geometric decay for long diffusions

    if verbose:
        print("[magic_denoise] data shape :", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "lowrank_k:", lowrank_k,
              "transform:", transform, "log_alpha:", log_alpha,
              "orig_alpha:", orig_alpha, "blend_alpha:", blend_alpha)

    # --------------------------------------------------------------
    # 1️⃣  Primary transformation (√‑Anscombe or log) and per‑cell normalisation
    # --------------------------------------------------------------
    if transform == "sqrt":
        X_trans = np.sqrt(X_arr + sqrt_const)            # Anscombe VST
        libsize = X_trans.sum(axis=1)                    # per‑cell library size in VST space
        X_norm = X_trans / libsize[:, None]              # rows sum to 1
        inv_transform = _invert_sqrt_transform
    elif transform == "log":
        X_trans = np.log1p(X_arr)
        libsize = X_trans.sum(axis=1)
        X_norm = X_trans / libsize[:, None]
        inv_transform = _invert_log_transform
    else:
        raise ValueError("`transform` must be either 'sqrt' or 'log'")

    # --------------------------------------------------------------
    # 2️⃣  HVG selection (genes used for graph construction only)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # simple variance fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected :", hvgs.size)

    X_graph = X_norm[:, hvgs]                 # matrix fed to the graph constructor

    # --------------------------------------------------------------
    # 3️⃣  Build the cell–cell graph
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
    diff_op = graph.diff_op                  # row‑stochastic diffusion operator (sparse)

    # --------------------------------------------------------------
    # 4️⃣  Diffuse the full normalised matrix (geometric weighting)
    # --------------------------------------------------------------
    diffused = _diffuse_weighted_average(
        X_norm,
        diff_op,
        n_iter=t,
        power=1,
        weight_decay=diff_weight_decay,
    )

    # --------------------------------------------------------------
    # 5️⃣  Low‑rank (truncated‑SVD) approximation
    # --------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # --------------------------------------------------------------
    # 6️⃣  Gene‑wise detection‑rate‑driven weighting of low‑rank vs diffusion
    # --------------------------------------------------------------
    eps = 1e-12
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)
    detect = _detection_rate(X_arr)                     # shape (genes,)

    weight_low = _gene_weight_lowrank(var_low, var_diff, detect, eps=eps)   # (1, genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # --------------------------------------------------------------
    # 7️⃣  Row‑normalisation before any mixing
    # --------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # --------------------------------------------------------------
    # 8️⃣  Masked mixing of original (non‑zero) entries – new step
    # --------------------------------------------------------------
    combined_norm = _mask_mix_original(
        combined_norm,
        X_norm,
        X_arr,
        orig_alpha=orig_alpha,
        eps=eps,
    )

    # --------------------------------------------------------------
    # 9️⃣  Optional blending with the original normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 🔟  Inverse transformation → back‑to‑counts (primary path)
    # --------------------------------------------------------------
    denoised_primary = inv_transform(combined_norm, libsize)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  SECOND LOG‑BASED DIFFUSION PATH (optional) + blending
    # --------------------------------------------------------------
    if log_alpha > 0.0:
        # ---- log‑space normalisation (re‑use the same graph) ----------
        X_log = np.log1p(X_arr)
        libsize_log = X_log.sum(axis=1)
        X_norm_log = X_log / libsize_log[:, None]

        # diffusion
        diffused_log = _diffuse_weighted_average(
            X_norm_log,
            diff_op,
            n_iter=t,
            power=1,
            weight_decay=diff_weight_decay,
        )
        # low‑rank
        lowrank_log = _lowrank_approximation(
            X_norm_log,
            n_components=lowrank_k,
            random_state=random_state,
        )
        # detection‑rate weighting (same detection vector works)
        var_low_log = np.var(lowrank_log, axis=0)
        var_diff_log = np.var(diffused_log, axis=0)
        weight_low_log = _gene_weight_lowrank(var_low_log, var_diff_log, detect, eps=eps)

        combined_log = lowrank_log * weight_low_log + diffused_log * (1.0 - weight_low_log)

        # row‑normalise
        row_sums_log = combined_log.sum(axis=1, keepdims=True)
        combined_norm_log = combined_log / np.maximum(row_sums_log, eps)

        # masked mixing for log path (same orig_alpha)
        combined_norm_log = _mask_mix_original(
            combined_norm_log,
            X_norm_log,
            X_arr,
            orig_alpha=orig_alpha,
            eps=eps,
        )
        if blend_alpha < 1.0:
            combined_norm_log = blend_alpha * combined_norm_log + (1.0 - blend_alpha) * X_norm_log

        # inverse log transform
        denoised_log = _invert_log_transform(combined_norm_log, libsize_log)

        # linear blend of the two count‑space matrices
        denoised = (1.0 - log_alpha) * denoised_primary + log_alpha * denoised_log
    else:
        denoised = denoised_primary

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # --------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)            # original per‑gene totals
        den_gene_sum = denoised.sum(axis=0) + eps   # avoid division by zero
        scale_factors = raw_gene_sum / den_gene_sum
        # Clip extreme factors to avoid amplifying noise
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors[None, :]

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Global count‑sum normalisation (keeps Poisson loss low)
    # --------------------------------------------------------------
    orig_total = X_arr.sum()
    den_total = denoised.sum() + eps
    global_factor = orig_total / den_total
    # Clip the global factor so we never blow up noise (reasonable range)
    global_factor = np.clip(global_factor, 0.5, 2.0)
    denoised = denoised * global_factor

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # --------------------------------------------------------------
    # 1️⃣6️⃣  Return dense array (same shape as input)
    # --------------------------------------------------------------
    return denoised
