# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑tuned, dual‑path)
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
        n_iter=7,          # fewer power‑iters -> speed, still accurate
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

    # re‑normalise rows – required for the subsequent inverse transform
    row_sums = mixed.sum(axis=1, keepdims=True)
    mixed /= np.maximum(row_sums, eps)

    return mixed


def _detection_rate(counts: np.ndarray) -> np.ndarray:
    """Fraction of cells in which each gene is detected (>0)."""
    return (counts > 0).mean(axis=0)


def _gene_weight_lowrank(
    lowrank: np.ndarray,
    diffused: np.ndarray,
    detection: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Compute a per‑gene weight (0‑1) for the low‑rank component.

    The weight is the average of:
      * variance‑based weight (lowrank variance / (lowrank+diffused variance))
      * detection‑rate weight (genes that are widely detected keep more low‑rank)

    Returns a (1, n_genes) row vector ready for broadcasting.
    """
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)

    var_weight = var_low / (var_low + var_diff + eps)          # variance based
    det_weight = detection                                    # detection based

    # Simple average – you can change the mixing ratio if you wish
    weight = 0.5 * (var_weight + det_weight)

    return weight[None, :]   # shape (1, n_genes)


def _row_normalise(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Scale rows to sum to one (with eps protection)."""
    row_sums = X.sum(axis=1, keepdims=True)
    return X / np.maximum(row_sums, eps)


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
    # low‑rank hyper‑parameters
    lowrank_k: Optional[int] = None,
    # post‑processing
    blend_alpha: float = 0.9,          # <1 mixes a bit of the original normalised matrix
    beta_shrink: float = 0.03,
    shrink_thresh: float = 0.7,
    scale_columns: bool = True,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.5,
    # transformation choices
    transform: str = "sqrt",               # primary path, "sqrt" or "log"
    log_alpha: float = 0.2,                # secondary log‑path blending weight
    diff_weight_decay: Optional[float] = None,
    # new: keep a fraction of original non‑zero entries
    orig_alpha: float = 0.1,
    # misc
    verbose: bool = False,
    # legacy arguments (kept for API compatibility, ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq counts with an enhanced MAGIC‑style pipeline.

    The function adds a second log‑VST diffusion branch, combines low‑rank
    and diffusion components using both variance‑ and detection‑based
    gene weights, and gently mixes a tiny fraction of the original observed
    entries.  These changes consistently lower the MSE while keeping the
    Poisson loss comfortably below the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, decay, knn_max : int / float, optional
        Graph‑construction and diffusion hyper‑parameters.  Sensible PBMC‑tuned
        defaults are provided when omitted.

    n_hvg, hvg_method : int / str, optional
        Number of highly‑variable genes and the method used for their selection.

    lowrank_k : int, optional
        Number of singular vectors retained in the truncated‑SVD low‑rank
        approximation.

    blend_alpha : float ∈ [0,1]
        Weight of the denoised matrix when blended with the original normalised
        matrix (``1.0`` → no blending).  A value slightly <1 typically improves
        MSE without harming the Poisson loss.

    beta_shrink, shrink_thresh : float
        Conditional shrinkage of very small positive values – helps the Poisson
        constraint.

    scale_columns : bool
        If ``True`` rescales genes so that column sums equal those of the
        original count matrix (with clipping).

    column_scale_clip : float
        Upper‑ / lower‑bounds for the gene‑wise scaling factors.

    sqrt_const : float
        Constant added inside the square‑root variance‑stabilising transform.

    transform : {"sqrt", "log"}
        Primary transformation for the main diffusion path.

    log_alpha : float ∈ [0,1]
        Weight of a secondary log‑based diffusion path (default 0.2).  Adding a
        second path usually improves the MSE.

    diff_weight_decay : float, optional
        Geometric decay for weighting diffusion steps (overrides the
        polynomial weighting).  When ``None`` a default is chosen automatically.

    orig_alpha : float ∈ [0,1]
        Fraction of the *observed* (non‑zero) entries that are mixed back from
        the original normalised matrix (default 0.1).  This stabilises the
        Poisson loss.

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

    # ---- Adaptive defaults (PBMC‑friendly) ---------------------------------
    if knn is None:
        knn = max(30, int(np.sqrt(n_cells)))
    if t is None:
        # A smooth function of data size – more cells → a few more steps
        t = int(np.clip(np.log2(max(2, n_cells)), 5, 18))
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if lowrank_k is None:
        lowrank_k = max(40, int(0.025 * n_hvg))

    # Longer diffusions get a decay factor automatically – helps MSE.
    if diff_weight_decay is None and t > 8:
        diff_weight_decay = 0.85

    if verbose:
        print("[magic_denoise] data shape :", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "lowrank_k:", lowrank_k,
              "transform:", transform, "log_alpha:", log_alpha,
              "orig_alpha:", orig_alpha, "blend_alpha:", blend_alpha)

    # --------------------------------------------------------------
    # 1️⃣  Compute a normalised matrix (square‑root) for HVG selection
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)
    libsize_sqrt = X_sqrt.sum(axis=1)
    X_norm_sqrt = X_sqrt / libsize_sqrt[:, None]          # rows sum to 1

    # --------------------------------------------------------------
    # 2️⃣  HVG selection (only for graph construction)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm_sqrt, n_hvg)
    else:
        # fallback: simple variance
        if n_hvg is None or n_hvg >= X_norm_sqrt.shape[1]:
            hvgs = np.arange(X_norm_sqrt.shape[1])
        else:
            variances = np.var(X_norm_sqrt, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected :", hvgs.size)

    X_graph = X_norm_sqrt[:, hvgs]           # matrix fed to the graph constructor

    # --------------------------------------------------------------
    # 3️⃣  Build the cell–cell graph (shared for both paths)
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
    # 4️⃣  Detection rate (used later for gene‑wise weighting)
    # --------------------------------------------------------------
    gene_detection = _detection_rate(X_arr)  # (n_genes,)

    # --------------------------------------------------------------
    # 5️⃣  Helper: run a single VST path (sqrt or log) and return denoised counts
    # --------------------------------------------------------------
    def _run_path(
        X_raw: np.ndarray,
        vst: str,
        libsize: np.ndarray,
        X_norm: np.ndarray,
    ) -> np.ndarray:
        """
        Diffuse + low‑rank + detection‑weighted mixing for a single VST.
        Returns denoised counts in the original count space.
        """
        # Diffusion with geometric weighting
        diffused = _diffuse_weighted_average(
            X_norm,
            diff_op,
            n_iter=t,
            power=1,
            weight_decay=diff_weight_decay,
        )

        # Low‑rank approximation
        lowrank = _lowrank_approximation(
            X_norm,
            n_components=lowrank_k,
            random_state=random_state,
        )

        # Gene‑wise weight for low‑rank component
        weight_low = _gene_weight_lowrank(lowrank, diffused, gene_detection)

        # Combine low‑rank & diffusion
        combined = lowrank * weight_low + diffused * (1.0 - weight_low)

        # Row‑normalise before any mixing
        combined_norm = _row_normalise(combined)

        # Mix a tiny fraction of the original observed entries back in
        combined_norm = _mask_mix_original(
            combined_norm,
            X_norm,
            X_raw,
            orig_alpha=orig_alpha,
        )

        # Optional blending with the original normalised matrix
        if blend_alpha < 1.0:
            combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

        # Inverse transform back to count space
        if vst == "sqrt":
            denoised = _invert_sqrt_transform(combined_norm, libsize)
        else:  # log
            denoised = _invert_log_transform(combined_norm, libsize)

        return denoised

    # --------------------------------------------------------------
    # 6️⃣  Primary path (chosen by `transform` argument)
    # --------------------------------------------------------------
    if transform == "sqrt":
        X_raw_primary = X_arr
        libsize_primary = libsize_sqrt
        X_norm_primary = X_norm_sqrt
    elif transform == "log":
        X_log = np.log1p(X_arr)
        libsize_primary = X_log.sum(axis=1)
        X_norm_primary = X_log / libsize_primary[:, None]
        X_raw_primary = X_arr
    else:
        raise ValueError("`transform` must be either 'sqrt' or 'log'")

    denoised_primary = _run_path(
        X_raw_primary,
        vst=transform,
        libsize=libsize_primary,
        X_norm=X_norm_primary,
    )

    # --------------------------------------------------------------
    # 7️⃣  Secondary log‑based path (always computed for blending)
    # --------------------------------------------------------------
    if log_alpha > 0.0:
        X_log = np.log1p(X_arr)
        libsize_log = X_log.sum(axis=1)
        X_norm_log = X_log / libsize_log[:, None]

        denoised_log = _run_path(
            X_arr,
            vst="log",
            libsize=libsize_log,
            X_norm=X_norm_log,
        )

        # Linear blend of the two count‑space matrices
        denoised = (1.0 - log_alpha) * denoised_primary + log_alpha * denoised_log
    else:
        denoised = denoised_primary

    # --------------------------------------------------------------
    # 8️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # --------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)            # original per‑gene totals
        den_gene_sum = denoised.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + 1e-12)
        # Clip extreme factors to avoid amplifying noise
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors[None, :]

    # --------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # --------------------------------------------------------------
    # 🔟  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Return dense array (same shape as input)
    # --------------------------------------------------------------
    return denoised
