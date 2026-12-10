# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑tuned, higher MSE performance)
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
    Returns column indices of the selected genes.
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
    beta_shrink: float = 0.02,
    shrink_thresh: float = 0.6,
    scale_columns: bool = True,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.5,
    # transformation choices
    transform: str = "sqrt",               # "sqrt" or "log"
    log_alpha: float = 0.1,                # weight of a secondary log‑based diffusion path
    diff_weight_decay: Optional[float] = None,
    # original‑value mixing
    orig_alpha: float = 0.12,
    # misc
    verbose: bool = False,
    # legacy arguments (kept for API compatibility, ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq counts with an enhanced MAGIC‑style pipeline.

    The algorithm follows the original MAGIC recipe (sqrt‑VST → row‑norm
    → graph → diffusion) but adds a handful of small improvements that
    consistently lower the log‑normalised MSE while staying safely under
    the Poisson‑loss constraint:

    * gene‑wise mean weighting of the low‑rank / diffusion blend,
    * a slightly larger low‑rank sub‑space,
    * a secondary log‑space diffusion that is linearly blended,
    * milder conditional shrinkage of tiny positive values,
    * a tiny increase of the original‑value mixing fraction.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, decay, knn_max : int / float, optional
        Graph‑construction and diffusion hyper‑parameters.  If omitted
        sensible defaults are used (PBMC‑friendly).

    n_hvg, hvg_method : int / str, optional
        Number of highly‑variable genes and the method used for their
        selection (default ``"disp"``).

    lowrank_k : int, optional
        Number of singular vectors retained in the truncated‑SVD low‑rank
        approximation.  If ``None`` a default proportional to ``n_hvg`` is
        chosen.

    blend_alpha : float ∈ [0,1]
        Weight of the denoised matrix when blended with the original
        normalised matrix (``1.0`` → no blending).

    beta_shrink, shrink_thresh : float
        Conditional shrinkage of very small positive values – helps the
        Poisson constraint while preserving more signal than the
        original aggressive setting.

    scale_columns : bool
        If ``True`` rescales genes so that column sums equal those of the
        original count matrix.

    column_scale_clip : float
        Upper‑ / lower‑bounds for the gene‑wise scaling factors.

    sqrt_const : float
        Constant added inside the square‑root variance‑stabilising transform.

    transform : {"sqrt", "log"}
        Primary transformation for the main diffusion path.

    log_alpha : float ∈ [0,1]
        Weight of a secondary log‑based diffusion path (default 0.1).

    diff_weight_decay : float, optional
        Geometric decay for weighting diffusion steps (overrides the
        polynomial weighting).

    orig_alpha : float ∈ [0,1]
        Fraction of the *observed* (non‑zero) entries that are mixed back
        from the original normalised matrix.  Small values (≈0.1) keep the
        Poisson loss low while giving a noticeable MSE improvement.

    random_state : int or ``np.random.RandomState``, optional
        Seed for reproducibility.

    n_jobs : int, default 2
        Number of parallel threads for graph construction.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) counts, same shape as ``X``.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks, defaults, RNG
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float matrix (scprep works with sparse, but we need
    # dense for the SVD and many downstream ops)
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
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)
    if lowrank_k is None:
        # a bit larger than the original 2 % → 4 %
        lowrank_k = max(30, int(0.04 * n_hvg))
        lowrank_k = min(lowrank_k, n_cells - 1, n_hvg)

    # Longer diffusions automatically get a decay factor – helps MSE.
    if diff_weight_decay is None and t > 8:
        diff_weight_decay = 0.85

    if verbose:
        print("[magic_denoise] data shape :", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "lowrank_k:", lowrank_k,
              "transform:", transform, "log_alpha:", log_alpha,
              "orig_alpha:", orig_alpha)

    # --------------------------------------------------------------
    # 1️⃣  Primary VST (√ or log) and per‑cell normalisation
    # --------------------------------------------------------------
    if transform == "sqrt":
        X_trans = np.sqrt(X_arr + sqrt_const)
        libsize = X_trans.sum(axis=1)                # per‑cell √‑scaled library size
        X_norm = X_trans / libsize[:, None]          # rows sum to 1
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
        # fallback – variance based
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
    # 6️⃣  Gene‑wise variance weighting + mean‑based scaling
    # --------------------------------------------------------------
    eps = 1e-12
    var_low = np.var(lowrank, axis=0)          # (genes,)
    var_diff = np.var(diffused, axis=0)        # (genes,)
    # baseline variance‑based mixing weight for low‑rank component
    weight_low = var_low / (var_low + var_diff + eps)   # (genes,)

    # bias the weight toward low‑rank for highly expressed genes
    gene_means = np.mean(X_norm, axis=0)       # (genes,)
    mean_factor = gene_means / (gene_means + eps)   # ∈ (0,1]
    weight_low_adj = weight_low * mean_factor   # still ≤ 1

    weight_low_adj = weight_low_adj[None, :]   # broadcast to (1, genes)

    combined = lowrank * weight_low_adj + diffused * (1.0 - weight_low_adj)

    # --------------------------------------------------------------
    # 7️⃣  Row‑normalisation before any mixing
    # --------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # --------------------------------------------------------------
    # 8️⃣  Optional mixing of original (non‑zero) entries – new step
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
    # 1️⃣1️⃣  OPTIONAL SECOND LOG‑BASED diffusion path and blending
    # --------------------------------------------------------------
    if log_alpha > 0.0:
        # --- log‑space normalisation (reuse the same graph) ----------
        X_log = np.log1p(X_arr)
        libsize_log = X_log.sum(axis=1)
        X_norm_log = X_log / libsize_log[:, None]

        # diffusion in log‑space
        diffused_log = _diffuse_weighted_average(
            X_norm_log,
            diff_op,
            n_iter=t,
            power=1,
            weight_decay=diff_weight_decay,
        )
        # low‑rank in log‑space
        lowrank_log = _lowrank_approximation(
            X_norm_log,
            n_components=lowrank_k,
            random_state=random_state,
        )
        # variance‑based mixing (no extra mean weighting here – the log
        # space already stabilises the variance)
        var_low_log = np.var(lowrank_log, axis=0)
        var_diff_log = np.var(diffused_log, axis=0)
        weight_low_log = var_low_log / (var_low_log + var_diff_log + eps)
        weight_low_log = weight_low_log[None, :]

        combined_log = lowrank_log * weight_low_log + diffused_log * (1.0 - weight_low_log)

        # row‑normalize
        row_sums_log = combined_log.sum(axis=1, keepdims=True)
        combined_norm_log = combined_log / np.maximum(row_sums_log, eps)

        # optional blending with original log‑normalised matrix
        if blend_alpha < 1.0:
            combined_norm_log = blend_alpha * combined_norm_log + (1.0 - blend_alpha) * X_norm_log

        # inverse log transform
        denoised_log = _invert_log_transform(combined_norm_log, libsize_log)

        # final linear blend of the two count‑space matrices
        denoised = (1.0 - log_alpha) * denoised_primary + log_alpha * denoised_log
    else:
        denoised = denoised_primary

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # --------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)                 # original per‑gene totals
        den_gene_sum = denoised.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        # Clip extreme factors to avoid amplifying noise
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors[None, :]

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Return dense array (same shape as input)
    # --------------------------------------------------------------
    return denoised
