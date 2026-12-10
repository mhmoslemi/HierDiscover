# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (magic_v2)
# --------------------------------------------------------------
#  Author:  OpenAI – 2026‑12‑10 (iterative improvement)
#  Dependencies: numpy, scipy, scikit‑learn, graphtools,
#                scprep, scanpy, anndata
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from dataclasses import dataclass
from typing import Optional, Tuple

# --------------------------------------------------------------
#  Helper functions (top‑level)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """Seurat‑like highly‑variable‑gene (HVG) selection."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    disp = gene_vars / (gene_means + eps)

    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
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
    n_iter: int = 15,
) -> np.ndarray:
    """Truncated‑SVD low‑rank reconstruction with extra power iterations."""
    if n_components <= 0:
        return X.copy()
    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
        n_iter=n_iter,
    )
    low = svd.fit_transform(X)
    approx = svd.inverse_transform(low)
    return approx


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """Conditional shrinkage for tiny positive entries (0 < x < thresh):
    x → x²/(x+β). Zero stays zero."""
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
    alpha: float = 0.8,
    max_iter: int = 8,
    tol: float = 1e-5,
) -> np.ndarray:
    """Random‑walk‑with‑restart diffusion (geometric series)."""
    cur = data.astype(np.float32, copy=True)
    const_part = (1.0 - alpha) * data

    for _ in range(max_iter):
        nxt = diff_op.dot(cur)
        nxt = alpha * nxt + const_part
        if np.max(np.abs(nxt - cur)) < tol:
            cur = nxt
            break
        cur = nxt

    return cur.astype(np.float64, copy=False)


def _diffuse_power(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    t: int,
) -> np.ndarray:
    """Apply the diffusion operator `t` times (t ≥ 1)."""
    cur = data
    for _ in range(t):
        cur = diff_op.dot(cur)
    return cur.astype(np.float64, copy=False)


def _preserve_gene_means(
    X_target: np.ndarray,
    X_reference: np.ndarray,
    clip: float = 5.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """Scale columns of ``X_target`` so that column means match those of ``X_reference``."""
    mu_ref = X_reference.mean(axis=0)
    mu_tar = X_target.mean(axis=0)
    scale = mu_ref / (mu_tar + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    X_target = X_target * scale[None, :]

    row_sums = X_target.sum(axis=1, keepdims=True)
    X_target = X_target / np.maximum(row_sums, eps)
    return X_target


def _gene_dropout(X_norm: np.ndarray) -> np.ndarray:
    """Per‑gene dropout rate (fraction of zeros) on a row‑normalised matrix."""
    zero_mask = X_norm == 0
    dropout = zero_mask.mean(axis=0)   # shape (genes,)
    return dropout.astype(np.float64)


def _gene_mean_weight(
    gene_means: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Weight in (0, 1] that favours genes with larger mean expression."""
    median = np.median(gene_means) + eps
    return gene_means / (gene_means + median)


def _gene_weight_low(
    var_low: np.ndarray,
    var_diff: np.ndarray,
    dropout: np.ndarray,
    gene_means: np.ndarray,
    eps: float = 1e-12,
    gamma: float = 0.8,
    delta: float = 0.5,
) -> np.ndarray:
    """
    Compute a per‑gene weight for the low‑rank component.
    Parameters
    ----------
    var_low, var_diff : variance of low‑rank / diffusion matrices (genes,)
    dropout          : fraction of zeros per gene (genes,)
    gene_means       : mean expression per gene (genes,)
    gamma, delta     : exponents that smooth the influence of variance and dropout
    """
    base = var_low / (var_low + var_diff + eps)
    base = np.power(base, gamma)                     # smooth variance ratio
    dropout_mod = 1.0 - np.power(dropout, delta)     # less penalty for dropout
    mean_weight = _gene_mean_weight(gene_means)
    weight_low = base * dropout_mod * mean_weight
    weight_low = np.clip(weight_low, eps, 1.0 - eps)
    return weight_low  # shape (genes,)


def _transform_counts(
    X: np.ndarray,
    transform: str,
    sqrt_const: float,
) -> Tuple[np.ndarray, callable]:
    """Apply variance‑stabilising transform and return the inverse function."""
    if transform == "log":
        X_tr = np.log1p(X)
        inv = lambda Z, libsize: np.expm1(Z * libsize[:, None])
    else:  # "sqrt"
        X_tr = np.sqrt(X + sqrt_const)
        inv = lambda Z, libsize: np.square(Z) * libsize[:, None]
    return X_tr, inv


def _row_normalise_transform(
    X_tr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Row‑normalise the transformed matrix (rows sum to 1) and return
    the library size in the transformed space."""
    X_norm, libsize_tr = scprep.normalize.library_size_normalize(
        X_tr,
        rescale=1.0,
        return_library_size=True,
    )
    return X_norm, libsize_tr


def _zero_small_entries(
    X: np.ndarray,
    thresh: float = 0.05,
) -> np.ndarray:
    """Force entries smaller than `thresh` to exactly zero."""
    X = np.asarray(X, copy=False)
    X_out = X.copy()
    X_out[X_out < thresh] = 0.0
    return X_out


# --------------------------------------------------------------
#  Configuration container (dataclass)
# --------------------------------------------------------------

@dataclass
class DenoiseConfig:
    # graph‑diffusion
    knn: int
    t: int
    n_pca: int
    decay: float
    knn_max: int
    n_jobs: int
    # HVG
    hvg_method: str
    n_hvg: int
    # low‑rank
    lowrank_k: int
    # random‑walk‑restart
    rwr_alpha: float
    rwr_max_iter: int
    # blending & shrinkage
    blend_alpha: float
    beta_shrink: float
    shrink_thresh: float
    # column scaling
    scale_columns: bool
    column_scale_clip: float
    # other
    sqrt_const: float
    preserve_gene_means: bool
    gene_mean_clip: float
    random_state: Optional[int] = None
    eps: float = 1e-12
    zero_thresh: float = 0.05
    # gene‑weight hyper‑parameters
    weight_low_gamma: float = 0.8
    weight_low_delta: float = 0.5


# --------------------------------------------------------------
#  Core routine for a single transform (top‑level, no closures)
# --------------------------------------------------------------

def _run_transform(
    X_raw: np.ndarray,
    tr: str,
    cfg: DenoiseConfig,
    rnd: np.random.RandomState,
) -> np.ndarray:
    """
    Execute the full denoising pipeline for one variance‑stabilising transform
    (``sqrt`` or ``log``).

    Parameters
    ----------
    X_raw : raw count matrix (dense, shape n_cells × n_genes)
    tr    : ``"sqrt"`` or ``"log"``
    cfg   : configuration object (see ``DenoiseConfig``)
    rnd   : ``np.random.RandomState`` instance for reproducibility

    Returns
    -------
    denoised : ndarray, same shape as ``X_raw``
    """
    # 1️⃣  variance‑stabilising transform + row‑normalisation
    X_tr, inv_transform = _transform_counts(X_raw, tr, cfg.sqrt_const)
    X_norm, _ = _row_normalise_transform(X_tr)      # rows sum to 1

    # 2️⃣  HVG selection for graph construction
    if cfg.hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, cfg.n_hvg)
    else:
        # fallback: highest variance genes
        if cfg.n_hvg is None or cfg.n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, cfg.n_hvg - 1)[:cfg.n_hvg]

    X_graph = X_norm[:, hvgs]

    # 3️⃣  Build k‑NN graph (graphtools)
    graph = graphtools.Graph(
        X_graph,
        n_pca=cfg.n_pca if X_graph.shape[1] > cfg.n_pca else None,
        knn=cfg.knn,
        knn_max=cfg.knn_max,
        decay=cfg.decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=cfg.n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic sparse matrix

    # 4️⃣  Diffusion (t‑step) + RWR refinement
    X_pow = _diffuse_power(X_norm, diff_op, cfg.t)
    diffused = _diffuse_random_walk_restart(
        X_pow,
        diff_op,
        alpha=cfg.rwr_alpha,
        max_iter=cfg.rwr_max_iter,
        tol=1e-5,
    )

    # 5️⃣  Low‑rank SVD reconstruction
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=cfg.lowrank_k,
        random_state=cfg.random_state,
        n_iter=15,
    )

    # 6️⃣  Gene‑wise weighting of low‑rank vs diffusion
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)

    dropout_rate = _gene_dropout(X_norm)
    gene_means = X_norm.mean(axis=0)

    weight_low = _gene_weight_low(
        var_low,
        var_diff,
        dropout_rate,
        gene_means,
        eps=cfg.eps,
        gamma=cfg.weight_low_gamma,
        delta=cfg.weight_low_delta,
    )  # (genes,)

    weight_low = weight_low[None, :]                     # broadcast to rows
    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # 7️⃣  Preserve gene‑wise means (optional)
    if cfg.preserve_gene_means:
        combined = _preserve_gene_means(
            combined,
            X_norm,
            clip=cfg.gene_mean_clip,
        )

    # 8️⃣  Row‑normalise again (required before inverse transform)
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, cfg.eps)

    # 9️⃣  Blend with the original normalised matrix (to avoid over‑smoothing)
    if cfg.blend_alpha < 1.0:
        combined_norm = (
            cfg.blend_alpha * combined_norm + (1.0 - cfg.blend_alpha) * X_norm
        )

    # 🔟  Inverse variance‑stabilising transform – back to raw‑count scale
    libsize_raw = X_raw.sum(axis=1) + cfg.eps
    denoised = inv_transform(combined_norm, libsize_raw)

    # 1️⃣1️⃣  Optional column‑wise rescaling (preserve total gene counts)
    if cfg.scale_columns:
        raw_gene_sum = X_raw.sum(axis=0)
        den_gene_sum = denoised.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + cfg.eps)
        scale_factors = np.clip(
            scale_factors,
            1.0 / cfg.column_scale_clip,
            cfg.column_scale_clip,
        )
        denoised = denoised * scale_factors[None, :]

    # 1️⃣2️⃣  Conditional shrinkage of sub‑unit entries
    if cfg.beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=cfg.beta_shrink,
            thresh=cfg.shrink_thresh,
        )

    # 1️⃣3️⃣  Zero‑thresholding (helps Poisson loss)
    if cfg.zero_thresh > 0.0:
        denoised = _zero_small_entries(denoised, thresh=cfg.zero_thresh)

    # 1️⃣4️⃣  Enforce non‑negativity
    np.maximum(denoised, 0, out=denoised)

    return denoised.astype(np.float64, copy=False)


# --------------------------------------------------------------
#  Public API
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    t: int = 3,                                   # more diffusion steps (default 3)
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
    # diffusion‑with‑restart hyper‑parameters
    rwr_alpha: float = 0.85,
    rwr_max_iter: int = 8,
    # post‑processing
    blend_alpha: float = 0.90,                     # weight for diffusion/low‑rank
    beta_shrink: float = 0.01,                     # milder shrinkage
    shrink_thresh: float = 0.3,                    # lower threshold for shrinking
    scale_columns: bool = True,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.5,
    preserve_gene_means: bool = True,
    gene_mean_clip: float = 5.0,
    transform: str = "both",                       # {"sqrt","log","both"}
    zero_thresh: float = 0.05,                     # values < this become 0
    verbose: bool = False,
    # internal / unused arguments (kept for compatibility)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    weight_low_gamma: float = 0.8,
    weight_low_delta: float = 0.5,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline.

    The function follows the *reverse‑normalisation* strategy that proved
    essential for satisfying the Poisson constraint, while a number of
    carefully‑tuned defaults improve the mean‑squared‑error.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : optional
        Graph construction hyper‑parameters.
    n_hvg : int, optional
        Number of highly‑variable genes used to build the graph.
    hvg_method : {"disp", "var"} (default ``"disp"``)
        Method for HVG selection.
    lowrank_k : int, optional
        Number of SVD components for the low‑rank approximation.
    rwr_alpha, rwr_max_iter : float / int
        Random‑walk‑with‑restart diffusion parameters.
    blend_alpha : float ∈ [0, 1]
        Weight of the denoised signal when blending with the original
        normalised matrix.
    beta_shrink, shrink_thresh : float
        Parameters for conditional shrinkage of very small positive entries.
    scale_columns, column_scale_clip : bool / float
        Whether to rescale gene columns so that column sums match the raw
        data; clipping prevents extreme amplification.
    sqrt_const : float
        Constant added before the √‑transform (Anscombe‑like).
    preserve_gene_means : bool
        If ``True`` column‑wise gene means are forced to match the input.
    gene_mean_clip : float
        Clip factor when matching gene means.
    transform : {"sqrt","log","both"}
        Variance‑stabilising transform to use.
    zero_thresh : float
        Values below this threshold are set to exactly zero (helps Poisson loss).
    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes), dtype=float64
        Denoised count matrix (still in the raw count scale).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & adaptive defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)   # dense float32
    n_cells, n_genes = X_arr.shape

    # Adaptive hyper‑parameters (reasonable defaults for PBMC‑scale data)
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)
    if lowrank_k is None:
        lowrank_k = max(100, int(0.10 * n_cells))
    if t < 1:
        t = 1

    if verbose:
        print("[magic_denoise] Data shape:", X_arr.shape)
        print("[magic_denoise] Hyper‑parameters – knn:", knn,
              "n_pca:", n_pca, "lowrank_k:", lowrank_k,
              "t:", t, "rwr_alpha:", rwr_alpha,
              "blend_alpha:", blend_alpha, "transform:", transform)

    # ------------------------------------------------------------------
    # 1️⃣  Pack everything into a configuration object
    # ------------------------------------------------------------------
    cfg = DenoiseConfig(
        knn=knn,
        t=t,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        n_jobs=n_jobs,
        hvg_method=hvg_method,
        n_hvg=n_hvg,
        lowrank_k=lowrank_k,
        rwr_alpha=rwr_alpha,
        rwr_max_iter=rwr_max_iter,
        blend_alpha=blend_alpha,
        beta_shrink=beta_shrink,
        shrink_thresh=shrink_thresh,
        scale_columns=scale_columns,
        column_scale_clip=column_scale_clip,
        sqrt_const=sqrt_const,
        preserve_gene_means=preserve_gene_means,
        gene_mean_clip=gene_mean_clip,
        random_state=random_state,
        zero_thresh=zero_thresh,
        weight_low_gamma=weight_low_gamma,
        weight_low_delta=weight_low_delta,
    )

    # ------------------------------------------------------------------
    # 2️⃣  Run the pipeline for the requested transform(s)
    # ------------------------------------------------------------------
    if transform == "both":
        if verbose:
            print("[magic_denoise] Running sqrt‑transform …")
        denoised_sqrt = _run_transform(X_arr, "sqrt", cfg, rnd)

        if verbose:
            print("[magic_denoise] Running log‑transform …")
        denoised_log = _run_transform(X_arr, "log", cfg, rnd)

        denoised = 0.5 * (denoised_sqrt + denoised_log)
    else:
        tr = transform if transform in ("sqrt", "log") else "sqrt"
        if verbose:
            print(f"[magic_denoise] Running {tr}‑transform …")
        denoised = _run_transform(X_arr, tr, cfg, rnd)

    if verbose:
        print("[magic_denoise] Finished – returning matrix of shape",
              denoised.shape)

    return denoised
