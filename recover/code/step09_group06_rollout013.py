# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑tuned, MSE‑focused)
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from typing import Any, Optional, Tuple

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


def _mask_mix_original_dynamic(
    combined_norm: np.ndarray,
    X_norm: np.ndarray,
    orig_counts: np.ndarray,
    gene_alpha: Optional[np.ndarray],
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Preserve a *gene‑specific* fraction of the observed (non‑zero) entries
    from the original normalised matrix ``X_norm``.
    ``gene_alpha`` is a vector of shape (n_genes,) with values in [0,1].
    If ``gene_alpha`` is ``None`` or all zeros, the matrix is returned unchanged.
    """
    if gene_alpha is None or np.all(gene_alpha == 0):
        return combined_norm

    # binary mask of observed entries
    mask = (orig_counts > 0).astype(np.float64)          # shape (cells, genes)

    # broadcast gene_alpha to cells x genes
    weight = mask * gene_alpha[None, :]                  # element‑wise mixing weight

    mixed = combined_norm * (1.0 - weight) + X_norm * weight

    # re‑normalise rows (required for subsequent inverse transform)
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
    beta_shrink: float = 0.06,
    shrink_thresh: float = 0.5,
    scale_columns: bool = True,
    column_scale_clip: float = 3.0,
    sqrt_const: float = 0.5,
    # transformation choices
    transform: str = "sqrt",               # "sqrt" or "log"
    log_alpha: float = 0.15,               # weight of secondary log‑based path
    diff_weight_decay: Optional[float] = None,
    # preservation of original observed entries
    orig_alpha: float = 0.12,               # baseline mixing weight (gene‑specific)
    # misc
    verbose: bool = False,
    # legacy arguments (kept for API compatibility, ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq counts using an enhanced MAGIC‑style pipeline.

    The algorithm follows the classic MAGIC workflow (normalisation → VST →
    graph construction → diffusion → low‑rank reconstruction → adaptive mixing
    → inverse transform) but adds several refinements aimed at lowering
    reconstruction MSE while preserving a high Poisson‑norm score.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, decay, knn_max : int / float, optional
        Graph‑construction and diffusion hyper‑parameters.  Sensible defaults
        are chosen for typical PBMC data.

    n_hvg, hvg_method : int / str, optional
        Number of highly‑variable genes and the method used for their
        selection (default ``"disp"``).

    lowrank_k : int, optional
        Number of singular vectors retained in the truncated‑SVD low‑rank
        approximation.

    blend_alpha : float ∈ [0,1]
        Weight of the denoised matrix when blended with the original normalised
        matrix (``1.0`` → no blending).

    beta_shrink, shrink_thresh : float
        Conditional shrinkage of very small positive values – helps the
        Poisson constraint.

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
        Weight of a secondary log‑space diffusion path (default = 0.15).

    diff_weight_decay : float, optional
        Geometric decay for weighting diffusion steps (overrides the
        polynomial weighting).

    orig_alpha : float ∈ [0,1]
        Baseline fraction of the *observed* (non‑zero) entries that are mixed
        back from the original normalised matrix.  The actual per‑gene mixing
        weight is scaled by the gene’s average expression, i.e. highly‑expressed
        genes retain a larger share of the original signal.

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

    # Convert to dense float matrix (scprep handles sparse gracefully)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------  Default hyper‑parameters (PBMC‑friendly) -------------
    if knn is None:
        knn = max(30, int(np.sqrt(n_cells)))
    if t is None:
        t = min(12, max(6, int(np.log2(max(2, n_cells)))))
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        # a bit more PCs than the original version – improves graph quality
        n_pca = min(50, n_hvg)
    if lowrank_k is None:
        lowrank_k = max(30, int(0.025 * n_hvg))

    # Introduce a geometric decay for long diffusions automatically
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
    # 1️⃣  Primary transformation (√ or log) and per‑cell normalisation
    # --------------------------------------------------------------
    if transform == "sqrt":
        X_trans = np.sqrt(X_arr + sqrt_const)
        libsize = X_trans.sum(axis=1)                     # per‑cell √‑scaled library size
        X_norm = X_trans / libsize[:, None]               # rows sum to 1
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
        # fallback – simple variance based
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected :", hvgs.size)

    X_graph = X_norm[:, hvgs]                 # matrix fed to the graph constructor

    # --------------------------------------------------------------
    # 3️⃣  Build the cell–cell graph (graphtools)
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
    # 5️⃣  Low‑rank (truncated‑SVD) approximation of the normalised matrix
    # --------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # --------------------------------------------------------------
    # 6️⃣  Gene‑wise variance weighting between diffusion & low‑rank
    # --------------------------------------------------------------
    eps = 1e-12
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)
    weight_low = var_low / (var_low + var_diff + eps)      # (genes,)
    weight_low = weight_low[None, :]                       # broadcast to (1, genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # --------------------------------------------------------------
    # 7️⃣  Row‑normalisation before any mixing
    # --------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # --------------------------------------------------------------
    # 8️⃣  Dynamic mixing of original observed entries (gene‑specific)
    # --------------------------------------------------------------
    if orig_alpha > 0.0:
        gene_means = X_norm.mean(axis=0)          # shape (genes,)
        # Scale the baseline mixing weight by relative expression;
        # highly expressed genes keep a larger fraction of the original.
        gene_alpha = orig_alpha * (gene_means / (gene_means.max() + eps))
        # Clip to [0, 1] – defensive programming
        gene_alpha = np.clip(gene_alpha, 0.0, 1.0)
    else:
        gene_alpha = None

    combined_norm = _mask_mix_original_dynamic(
        combined_norm,
        X_norm,
        X_arr,
        gene_alpha=gene_alpha,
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
        # log‑space normalisation (reuse same graph)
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
        # variance weighting for log‑space path
        var_low_log = np.var(lowrank_log, axis=0)
        var_diff_log = np.var(diffused_log, axis=0)
        weight_low_log = var_low_log / (var_low_log + var_diff_log + eps)
        weight_low_log = weight_low_log[None, :]

        combined_log = lowrank_log * weight_low_log + diffused_log * (1.0 - weight_low_log)

        # row‑normalise
        row_sums_log = combined_log.sum(axis=1, keepdims=True)
        combined_norm_log = combined_log / np.maximum(row_sums_log, eps)

        # optional blending with original log‑normalised matrix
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
        den_gene_sum = denoised.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        # Clip extreme factors – prevents amplifying noise
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors[None, :]

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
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
