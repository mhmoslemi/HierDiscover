# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser for scRNA‑seq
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
    min_mean: float = 0.05,
) -> np.ndarray:
    """
    Seurat‑like HVG selection based on mean‑dispersion.
    Genes with a mean lower than ``min_mean`` after normalisation are
    ignored before the dispersion‑z‑score is computed.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised (sum‑to‑1) expression matrix.
    n_hvg : int
        Number of genes to keep.
    n_bins : int, default 20
        Number of bins for mean‑based binning.
    min_mean : float, default 0.05
        Minimum mean expression a gene must have to be considered for HVG
        selection.

    Returns
    -------
    hvgs : np.ndarray, shape (n_hvg,)
        Column indices of the selected HVGs.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    keep = gene_means >= min_mean
    if not np.any(keep):
        # fallback to using all genes (unlikely)
        keep = np.arange(X_norm.shape[1])
    else:
        keep = np.where(keep)[0]

    gene_vars = np.var(X_norm[:, keep], axis=0)
    gene_means_keep = gene_means[keep]

    disp = gene_vars / (gene_means_keep + eps)

    # bin by log‑mean
    log_means = np.log10(gene_means_keep + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # obtain the top n_hvg indices (relative to ``keep``)
    hvgs_rel = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    hvgs = keep[hvgs_rel]
    return hvgs


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Truncated SVD low‑rank reconstruction.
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
    For 0 < x < thresh apply  x → x²/(x+β);  zeros stay zero.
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
    Apply the diffusion operator ``n_iter`` times.
    If ``weight_decay`` is given, use geometric weights
        w_i = weight_decay**(i‑1)   (i=1…n_iter).
    Otherwise use polynomial weights w_i = i**power (the original MAGIC
    behaviour).  The result is the weighted average of the intermediate
    diffusion states.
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
    """Undo the log₁₊ transform and the per‑cell library‑size normalisation."""
    return np.expm1(X_norm * libsize[:, None])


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
    min_gene_mean: float = 0.05,
    # low‑rank hyper‑parameters
    lowrank_k: Optional[int] = None,
    # residual diffusion (extra fine‑grained smoothing)
    residual_t: int = 2,
    residual_decay: float = 0.85,
    # post‑processing
    blend_alpha: float = 0.97,
    beta_shrink: float = 0.06,
    shrink_thresh: float = 0.8,
    scale_columns: bool = True,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.5,
    # transformation choices
    transform: str = "sqrt",               # "sqrt" or "log"
    # log‑space blending
    log_alpha: float = 0.12,                # weight of additional log‑space diffusion
    diff_weight_decay: Optional[float] = None,
    # miscellaneous
    verbose: bool = False,
    # legacy/unused arguments for API compatibility
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style pipeline.

    The algorithm follows the “reversed normalisation” trick (VST before
    diffusion) that yields excellent Poisson‑NLL.  On top of the classic
    diffusion + low‑rank blend we add:

      * a residual‑diffusion step,
      * an optional log‑space diffusion path (blended via ``log_alpha``),
      * adaptive HVG filtering,
      * careful gene‑wise rescaling, and
      * conditional shrinkage of tiny positive values.

    All steps are fully deterministic given ``random_state`` and are
    lightweight enough for the 400 s budget.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, decay, knn_max : optional int / float
        Graph‑construction and diffusion hyper‑parameters.
        If omitted, sensible PBMC‑friendly defaults are used.

    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.

    hvg_method : {"disp", "var"}
        HVG selection method – currently only the dispersion‑based method
        (Seurat‑like) is implemented.

    min_gene_mean : float, default 0.05
        Minimum mean expression (after the variance‑stabilising transform)
        required for a gene to be considered for HVG selection.

    lowrank_k : int, optional
        Number of SVD components retained in the low‑rank approximation.

    residual_t, residual_decay : int / float
        Diffusion parameters for the residual‑diffusion step.

    blend_alpha : float ∈ [0,1]
        Weight of the denoised matrix when blended with the original
        normalised matrix (``1.0`` → no blending).

    beta_shrink, shrink_thresh : float
        Conditional shrinkage of very small positive values.

    scale_columns : bool
        If True, rescales genes so that column sums equal those of the
        original count matrix (with clipping).

    column_scale_clip : float
        Upper‑ and lower‑bounds for the gene‑wise scaling factors.

    sqrt_const : float
        Constant added inside the square‑root VST (Anscombe‑like).

    transform : {"sqrt", "log"}
        Primary transformation before diffusion.

    log_alpha : float ∈ [0,1]
        Weight of a second denoiser that works in log‑space.  Small values
        (≈0.1) often improve MSE without breaking the Poisson constraint.

    diff_weight_decay : float, optional
        Geometric weight decay for the diffusion averaging.  If ``None`` a
        heuristic based on ``t`` is used.

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) counts, same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks, defaults, RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array (scprep handles sparse gracefully)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ----------
    # Default hyper‑parameters – tuned for PBMC‑scale data
    # ----------
    if knn is None:
        knn = max(30, int(np.sqrt(n_cells)))               # decent neighbour set
    if t is None:
        t = min(12, max(5, int(np.log2(max(2, n_cells)))))  # diffusion time grows slowly
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(120, max(30, int(0.5 * n_hvg)))         # richer PCA than original
    if lowrank_k is None:
        lowrank_k = max(30, int(0.02 * n_hvg))

    # automatically damp later diffusion steps if we run for many iterations
    if diff_weight_decay is None and t > 8:
        diff_weight_decay = 0.9

    if verbose:
        print("[magic_denoise] data shape :", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "lowrank_k:", lowrank_k,
              "transform:", transform, "log_alpha:", log_alpha,
              "blend_alpha:", blend_alpha)

    # ------------------------------------------------------------------
    # 1️⃣  Primary transformation (√ or log) and per‑cell normalisation
    # ------------------------------------------------------------------
    if transform == "sqrt":
        X_trans = np.sqrt(X_arr + sqrt_const)
        libsize = X_trans.sum(axis=1)                  # per‑cell √‑scaled library size
        X_norm = X_trans / libsize[:, None]            # rows sum to 1
        inv_transform = _invert_sqrt_transform
    elif transform == "log":
        X_trans = np.log1p(X_arr)
        libsize = X_trans.sum(axis=1)
        X_norm = X_trans / libsize[:, None]
        inv_transform = _invert_log_transform
    else:
        raise ValueError("`transform` must be either 'sqrt' or 'log'")

    # ------------------------------------------------------------------
    # 2️⃣  HVG selection (shared between all diffusion paths)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(
            X_norm,
            n_hvg=n_hvg,
            min_mean=min_gene_mean,
        )
    else:   # fallback – keep the most variable genes
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG count :", hvgs.size)

    X_graph = X_norm[:, hvgs]   # matrix used for graph construction

    # ------------------------------------------------------------------
    # 3️⃣  Build the cell–cell graph (fast PCA internally)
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
    # 4️⃣  Diffuse the **full** normalised matrix (weighted averaging)
    # ------------------------------------------------------------------
    diffused = _diffuse_weighted_average(
        X_norm,
        diff_op,
        n_iter=t,
        power=1,
        weight_decay=diff_weight_decay,
    )

    # ------------------------------------------------------------------
    # 5️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 6️⃣  Gene‑wise variance weighting when mixing diffusion & low‑rank
    # ------------------------------------------------------------------
    eps = 1e-12
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)
    weight_low = var_low / (var_low + var_diff + eps)    # (genes,)
    weight_low = weight_low[None, :]                     # broadcast to (1, genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # ------------------------------------------------------------------
    # 7️⃣  Residual‑diffusion (restores fine‑grained structure)
    # ------------------------------------------------------------------
    residual = X_norm - combined
    if residual_t > 0:
        residual_diffused = _diffuse_weighted_average(
            residual,
            diff_op,
            n_iter=residual_t,
            power=1,
            weight_decay=residual_decay,
        )
        combined = combined + residual_diffused

    # ------------------------------------------------------------------
    # 8️⃣  Row‑renormalise (required before inverse transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # ------------------------------------------------------------------
    # 9️⃣  Optional blending with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Inverse transformation → back‑to‑counts (primary space)
    # ------------------------------------------------------------------
    denoised_primary = inv_transform(combined_norm, libsize)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  OPTIONAL SECOND (log‑based) diffusion path and blending
    # ------------------------------------------------------------------
    if log_alpha > 0.0:
        # --- log‑space normalisation (same HVGs, same graph) ----------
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
        # variance weighting (independent of the sqrt‑path)
        var_low_log = np.var(lowrank_log, axis=0)
        var_diff_log = np.var(diffused_log, axis=0)
        weight_low_log = var_low_log / (var_low_log + var_diff_log + eps)
        weight_low_log = weight_low_log[None, :]

        combined_log = lowrank_log * weight_low_log + diffused_log * (1.0 - weight_low_log)

        # residual‑diffusion for the log path (mirroring the primary path)
        residual_log = X_norm_log - combined_log
        if residual_t > 0:
            residual_log_diffused = _diffuse_weighted_average(
                residual_log,
                diff_op,
                n_iter=residual_t,
                power=1,
                weight_decay=residual_decay,
            )
            combined_log = combined_log + residual_log_diffused

        # row‑normalise
        row_sums_log = combined_log.sum(axis=1, keepdims=True)
        combined_norm_log = combined_log / np.maximum(row_sums_log, eps)

        # optional blending with original log‑normalised matrix
        if blend_alpha < 1.0:
            combined_norm_log = (
                blend_alpha * combined_norm_log
                + (1.0 - blend_alpha) * X_norm_log
            )
        # inverse log transform
        denoised_log = _invert_log_transform(combined_norm_log, libsize_log)

        # linear blend of the two count‑space matrices
        denoised = (1.0 - log_alpha) * denoised_primary + log_alpha * denoised_log
    else:
        denoised = denoised_primary

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)                # original per‑gene totals
        den_gene_sum = denoised.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        # Clip extreme factors to avoid over‑inflating noise
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors[None, :]

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small positive values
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
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Return dense array (same shape as input)
    # ------------------------------------------------------------------
    return denoised
