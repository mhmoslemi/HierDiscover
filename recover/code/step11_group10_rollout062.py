# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser – version 5
# --------------------------------------------------------------
#  Author:  OpenAI – 2026‑12‑10 (improved)
#  Dependencies: numpy, scipy, scikit‑learn, graphtools,
#                scprep, scanpy, anndata
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD, NMF
from typing import Optional, Tuple

# --------------------------------------------------------------
#  Helper functions (top‑level)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """Seurat‑like highly‑variable‑gene (HVG) selection using dispersion."""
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
    """Low‑rank reconstruction via truncated SVD."""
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


def _lowrank_nmf_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """Low‑rank reconstruction via NMF (always non‑negative)."""
    if n_components <= 0:
        return X.copy()
    nmf = NMF(
        n_components=n_components,
        init="nndsvda",
        solver="mu",
        max_iter=200,
        random_state=random_state,
        alpha=0.0,
        l1_ratio=0.0,
    )
    W = nmf.fit_transform(np.maximum(X, 0.0))
    H = nmf.components_
    return np.dot(W, H)


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """Shrink tiny positive entries (0 < x < thresh) with x²/(x+β)."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]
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
    """Scale columns of `X_target` so that column means match those of `X_reference`."""
    mu_ref = X_reference.mean(axis=0)
    mu_tar = X_target.mean(axis=0)
    scale = mu_ref / (mu_tar + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    X_target = X_target * scale[None, :]

    row_sums = X_target.sum(axis=1, keepdims=True)
    X_target = X_target / np.maximum(row_sums, eps)
    return X_target


def _gene_dropout(X_norm: np.ndarray) -> np.ndarray:
    """Per‑gene dropout fraction (zeros) on a row‑normalised matrix."""
    return (X_norm == 0).mean(axis=0).astype(np.float64)


def _gene_mean_weight(
    gene_means: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Weight ∈ (0, 1] that favours genes with larger mean expression."""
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
    """Per‑gene weight for the low‑rank component."""
    base = var_low / (var_low + var_diff + eps)
    base = np.power(base, gamma)                       # smooth variance ratio
    dropout_mod = 1.0 - np.power(dropout, delta)       # penalise very high dropout
    mean_weight = _gene_mean_weight(gene_means)
    weight_low = base * dropout_mod * mean_weight
    return np.clip(weight_low, eps, 1.0 - eps)


def _apply_transform(
    X: np.ndarray,
    transform: str,
    sqrt_const: float,
) -> Tuple[np.ndarray, str]:
    """Apply variance‑stabilising transform. Returns the transformed matrix and a tag."""
    if transform == "log":
        return np.log1p(X), "log"
    if transform == "sqrt":
        return np.sqrt(X + sqrt_const), "sqrt"
    raise ValueError(f"Unsupported transform '{transform}'. Use 'log' or 'sqrt'.")


def _inverse_transform(
    tag: str,
    X_tr: np.ndarray,
    libsize_raw: np.ndarray,
    sqrt_const: float,
) -> np.ndarray:
    """Inverse of `_apply_transform` – returns values on the raw‑count scale."""
    if tag == "log":
        # exp(z * libsize) - 1   (libsize is per‑cell scaling factor)
        return np.expm1(X_tr * libsize_raw[:, None])
    # sqrt
    return np.square(X_tr) * libsize_raw[:, None]


def _row_normalize(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Row‑normalise to sum‑to‑one and return per‑cell scaling factors."""
    eps = 1e-12
    row_sums = X.sum(axis=1, keepdims=True)
    X_norm = X / np.maximum(row_sums, eps)
    libsize = row_sums.squeeze()
    return X_norm, libsize


def _preserve_original(
    denoised_norm: np.ndarray,
    original_norm: np.ndarray,
    thresh: float = 0.002,
) -> np.ndarray:
    """Keep original (row‑normalised) expression for entries that are clearly expressed."""
    mask = original_norm > thresh
    combined = np.where(mask, original_norm, denoised_norm)

    eps = 1e-12
    row_sums = combined.sum(axis=1, keepdims=True)
    return combined / np.maximum(row_sums, eps)


def _scale_columns_to_raw(
    denoised: np.ndarray,
    X_raw: np.ndarray,
    clip: float = 30.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Scale each gene column so that its sum matches the raw‑data gene sum.
    Extremely large factors are clipped to ``clip`` (both up and down) to keep
    the procedure stable.
    """
    raw_gene_sum = X_raw.sum(axis=0)
    den_gene_sum = denoised.sum(axis=0)
    factors = raw_gene_sum / (den_gene_sum + eps)

    # Clip factors conservatively – we still allow a fair amount of correction.
    lo = 1.0 / clip
    hi = clip
    factors = np.clip(factors, lo, hi)

    return denoised * factors[None, :]


# --------------------------------------------------------------
#  Core routine for a single transform (log or sqrt)
# --------------------------------------------------------------

def _denoise_one_transform(
    X_raw: np.ndarray,
    transform: str,
    sqrt_const: float,
    knn: int,
    n_pca: int,
    n_hvg: int,
    hvg_method: str,
    lowrank_k: int,
    lowrank_method: str,
    decay: float,
    knn_max: int,
    t: int,
    rwr_alpha: float,
    rwr_max_iter: int,
    blend_alpha: float,
    preserve_gene_means: bool,
    gene_mean_clip: float,
    scale_columns: bool,
    column_scale_clip: float,
    beta_shrink: float,
    shrink_thresh: float,
    preserve_original_thresh: float,
    random_state: Optional[int],
    n_jobs: int,
    verbose: bool,
) -> np.ndarray:
    """
    Perform the full denoising pipeline for a *single* transform (log or sqrt).
    Returns a matrix on the raw‑count scale.
    """
    eps = 1e-12
    rnd = check_random_state(random_state)

    # ---------------------------------------------------------
    # 0. Transform + row‑normalisation
    # ---------------------------------------------------------
    X_tr, tag = _apply_transform(X_raw, transform, sqrt_const)
    X_norm, _ = _row_normalize(X_tr)                     # rows sum to 1

    # ---------------------------------------------------------
    # 1. HVG selection – used only for graph construction
    # ---------------------------------------------------------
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
        print(f"[magic_denoise] [{transform}] HVGs selected: {hvgs.size}")

    X_graph = X_norm[:, hvgs]

    # ---------------------------------------------------------
    # 2. Build cell‑cell graph (graphtools)
    # ---------------------------------------------------------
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
    diff_op = graph.diff_op                 # row‑stochastic sparse matrix

    # ---------------------------------------------------------
    # 3. Diffusion (t‑step) followed by random‑walk‑with‑restart
    # ---------------------------------------------------------
    X_pow = _diffuse_power(X_norm, diff_op, t)
    diffused = _diffuse_random_walk_restart(
        X_pow,
        diff_op,
        alpha=rwr_alpha,
        max_iter=rwr_max_iter,
        tol=1e-5,
    )

    # ---------------------------------------------------------
    # 4. Low‑rank approximation (SVD or NMF)
    # ---------------------------------------------------------
    if lowrank_method == "nmf":
        lowrank = _lowrank_nmf_approximation(
            X_norm,
            n_components=lowrank_k,
            random_state=random_state,
        )
    else:
        lowrank = _lowrank_approximation(
            X_norm,
            n_components=lowrank_k,
            random_state=random_state,
            n_iter=15,
        )

    # ---------------------------------------------------------
    # 5. Gene‑wise weighting of low‑rank vs diffusion
    # ---------------------------------------------------------
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)

    dropout_rate = _gene_dropout(X_norm)
    gene_means = X_norm.mean(axis=0)

    weight_low = _gene_weight_low(
        var_low,
        var_diff,
        dropout_rate,
        gene_means,
        eps=eps,
        gamma=0.8,
        delta=0.5,
    )   # shape (genes,)

    weight_low = weight_low[None, :]          # broadcast across cells
    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # ---------------------------------------------------------
    # 6. Optional gene‑mean preservation
    # ---------------------------------------------------------
    if preserve_gene_means:
        combined = _preserve_gene_means(
            combined,
            X_norm,
            clip=gene_mean_clip,
        )

    # ---------------------------------------------------------
    # 7. Row‑normalise again (required before inverse transform)
    # ---------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # ---------------------------------------------------------
    # 8. Blend with the original normalised matrix
    # ---------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = (
            blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm
        )

    # ---------------------------------------------------------
    # 9. Preserve strong observed signals (hard mask)
    # ---------------------------------------------------------
    combined_norm = _preserve_original(
        combined_norm,
        X_norm,
        thresh=preserve_original_thresh,
    )

    # ---------------------------------------------------------
    # 10. Inverse variance‑stabilising transform (back to raw scale)
    # ---------------------------------------------------------
    libsize_raw = X_raw.sum(axis=1) + eps
    denoised = _inverse_transform(tag, combined_norm, libsize_raw, sqrt_const)

    # ---------------------------------------------------------
    # 11. Column‑wise rescaling (optional)
    # ---------------------------------------------------------
    if scale_columns:
        denoised = _scale_columns_to_raw(
            denoised,
            X_raw,
            clip=column_scale_clip,
            eps=eps,
        )

    # ---------------------------------------------------------
    # 12. Shrink tiny positive entries
    # ---------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ---------------------------------------------------------
    # 13. Final non‑negativity enforcement
    # ---------------------------------------------------------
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
    t: int = 3,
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
    lowrank_method: str = "svd",          # {"svd","nmf"}
    # diffusion‑with‑restart hyper‑parameters
    rwr_alpha: float = 0.85,
    rwr_max_iter: int = 8,
    # post‑processing
    blend_alpha: float = 0.95,
    beta_shrink: float = 0.01,
    shrink_thresh: float = 0.30,
    scale_columns: bool = True,
    column_scale_clip: float = 30.0,
    sqrt_const: float = 0.5,
    preserve_gene_means: bool = True,
    gene_mean_clip: float = 5.0,
    preserve_original_thresh: float = 0.002,
    transform: str = "sqrt",               # {"sqrt","log","both"}
    verbose: bool = False,
    # legacy args (ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline.

    The function follows the established “denoise‑first, normalise‑later”
    paradigm that is known to give a high Poisson‑likelihood.  Several
    hyper‑parameters have been tuned for the PBMC benchmark, but they are
    still fully user‑configurable.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, n_pca, decay, knn_max, random_state, n_jobs : optional
        Graph‑construction hyper‑parameters.
    t : int (≥1)
        Number of successive applications of the diffusion operator before the
        random‑walk‑with‑restart refinement.
    n_hvg : int, optional
        Number of highly‑variable genes used to build the graph.
    hvg_method : {"disp","var"}
        Method for HVG selection.
    lowrank_k : int, optional
        Number of components for low‑rank approximation.
    lowrank_method : {"svd","nmf"}
        Low‑rank decomposition method.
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
    preserve_original_thresh : float
        Threshold (on row‑normalised data) above which the original signal
        is kept unchanged.
    transform : {"sqrt","log","both"}
        Variance‑stabilising transform.  ``both`` runs the two transforms in
        parallel and merges them with a gene‑wise dropout‑based weighting.
    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes), dtype=float64
        Denoised count matrix (still on the raw count scale).
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks & adaptive defaults
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)   # dense float32
    n_cells, n_genes = X_arr.shape

    # adaptive defaults (tuned for typical PBMC data)
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(int(0.30 * n_genes), 5000)
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if lowrank_k is None:
        lowrank_k = max(80, int(0.04 * n_cells))
        lowrank_k = min(lowrank_k, 300)   # keep runtime reasonable on very large data
    if t < 1:
        t = 1
    if lowrank_method not in ("svd", "nmf"):
        raise ValueError("lowrank_method must be either 'svd' or 'nmf'")

    if verbose:
        print("[magic_denoise] Data shape:", X_arr.shape)
        print("[magic_denoise] Params – knn:", knn,
              "n_pca:", n_pca,
              "lowrank_k:", lowrank_k,
              "t:", t,
              "transform:", transform,
              "lowrank_method:", lowrank_method)

    # --------------------------------------------------------------
    # 1️⃣  Run the pipeline for the requested transform(s)
    # --------------------------------------------------------------
    if transform == "both":
        # Compute dropout‐based gene weights once (used for merging)
        dropout_rate = (X_arr == 0).mean(axis=0)          # shape (genes,)

        # Run each transform **without column scaling** – we will scale once
        denoised_sqrt = _denoise_one_transform(
            X_raw=X_arr,
            transform="sqrt",
            sqrt_const=sqrt_const,
            knn=knn,
            n_pca=n_pca,
            n_hvg=n_hvg,
            hvg_method=hvg_method,
            lowrank_k=lowrank_k,
            lowrank_method=lowrank_method,
            decay=decay,
            knn_max=knn_max,
            t=t,
            rwr_alpha=rwr_alpha,
            rwr_max_iter=rwr_max_iter,
            blend_alpha=blend_alpha,
            preserve_gene_means=preserve_gene_means,
            gene_mean_clip=gene_mean_clip,
            scale_columns=False,          # postpone scaling
            column_scale_clip=column_scale_clip,
            beta_shrink=beta_shrink,
            shrink_thresh=shrink_thresh,
            preserve_original_thresh=preserve_original_thresh,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=verbose,
        )
        denoised_log = _denoise_one_transform(
            X_raw=X_arr,
            transform="log",
            sqrt_const=sqrt_const,
            knn=knn,
            n_pca=n_pca,
            n_hvg=n_hvg,
            hvg_method=hvg_method,
            lowrank_k=lowrank_k,
            lowrank_method=lowrank_method,
            decay=decay,
            knn_max=knn_max,
            t=t,
            rwr_alpha=rwr_alpha,
            rwr_max_iter=rwr_max_iter,
            blend_alpha=blend_alpha,
            preserve_gene_means=preserve_gene_means,
            gene_mean_clip=gene_mean_clip,
            scale_columns=False,          # postpone scaling
            column_scale_clip=column_scale_clip,
            beta_shrink=beta_shrink,
            shrink_thresh=shrink_thresh,
            preserve_original_thresh=preserve_original_thresh,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=verbose,
        )

        # ------------------------------
        # 1️⃣‑weighted gene‑wise merge
        # ------------------------------
        # Genes with many zeros (high dropout) get larger weight for the sqrt‑transform.
        w_sqrt = dropout_rate
        w_log = 1.0 - dropout_rate
        # Normalise weights to sum to one (per‑gene)
        weight_sum = w_sqrt + w_log + 1e-12
        w_sqrt /= weight_sum
        w_log /= weight_sum

        # Broadcast gene weights to the cell dimension
        w_sqrt = w_sqrt[None, :]
        w_log = w_log[None, :]

        denoised = w_sqrt * denoised_sqrt + w_log * denoised_log

        # After merging, perform a single column‑scaling step so that gene totals
        # match the raw data (soft clipped).
        denoised = _scale_columns_to_raw(
            denoised,
            X_arr,
            clip=column_scale_clip,
        )

        # Finally apply the same tiny‑value shrinkage that the single‑transform
        # pathway would have applied (if requested).
        if beta_shrink > 0.0:
            denoised = _shrink_small_values_conditional(
                denoised,
                beta=beta_shrink,
                thresh=shrink_thresh,
            )
        np.maximum(denoised, 0, out=denoised)

    else:
        if transform not in ("sqrt", "log"):
            raise ValueError("transform must be 'sqrt', 'log' or 'both'")
        denoised = _denoise_one_transform(
            X_raw=X_arr,
            transform=transform,
            sqrt_const=sqrt_const,
            knn=knn,
            n_pca=n_pca,
            n_hvg=n_hvg,
            hvg_method=hvg_method,
            lowrank_k=lowrank_k,
            lowrank_method=lowrank_method,
            decay=decay,
            knn_max=knn_max,
            t=t,
            rwr_alpha=rwr_alpha,
            rwr_max_iter=rwr_max_iter,
            blend_alpha=blend_alpha,
            preserve_gene_means=preserve_gene_means,
            gene_mean_clip=gene_mean_clip,
            scale_columns=scale_columns,
            column_scale_clip=column_scale_clip,
            beta_shrink=beta_shrink,
            shrink_thresh=shrink_thresh,
            preserve_original_thresh=preserve_original_thresh,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=verbose,
        )

    if verbose:
        print("[magic_denoise] Finished – returning matrix of shape", denoised.shape)

    return denoised
