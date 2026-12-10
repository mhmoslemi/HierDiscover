# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser – version 5
# --------------------------------------------------------------
#  Author:  OpenAI – 2026‑12‑10 (iterative + tweaks)
#  Dependencies: numpy, scipy, scikit‑learn, graphtools,
#                scprep, scanpy, anndata
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
import anndata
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
    max_dropout: float = 0.9,
) -> np.ndarray:
    """Seurat‑like HVG selection based on dispersion, but drop genes that are
    expressed in < (1‑max_dropout) % of cells."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    disp = gene_vars / (gene_means + eps)

    # Dropout filter
    dropout = (X_norm == 0).mean(axis=0)
    keep_mask = dropout <= max_dropout
    if not np.any(keep_mask):
        keep_mask[:] = True   # fall back to all genes if filter is too strict

    # Bin by mean expression
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1

    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = (bin_idx == i) & keep_mask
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
    """Truncated SVD low‑rank reconstruction."""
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
    """Non‑negative matrix factorisation low‑rank reconstruction."""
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
    approx = np.dot(W, H)
    return approx


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """Shrink tiny positive entries (0 < x < thresh) with x²/(x+β)."""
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


def _diffuse_power(data: np.ndarray, diff_op: sp.spmatrix, t: int) -> np.ndarray:
    """Apply diffusion operator `t` times (t ≥ 1)."""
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
    # re‑normalise rows
    row_sums = X_target.sum(axis=1, keepdims=True)
    X_target = X_target / np.maximum(row_sums, eps)
    return X_target


def _gene_dropout(X_norm: np.ndarray) -> np.ndarray:
    """Per‑gene dropout rate (fraction of zeros) on a row‑normalised matrix."""
    return (X_norm == 0).mean(axis=0)


def _gene_mean_weight(gene_means: np.ndarray, eps: float = 1e-12) -> np.ndarray:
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
    Compute per‑gene weight for the low‑rank component.
    """
    base = var_low / (var_low + var_diff + eps)
    base = np.power(base, gamma)
    dropout_mod = 1.0 - np.power(dropout, delta)
    mean_weight = _gene_mean_weight(gene_means)
    weight_low = base * dropout_mod * mean_weight
    weight_low = np.clip(weight_low, eps, 1.0 - eps)
    return weight_low


def _apply_transform(
    X: np.ndarray,
    transform: str,
    sqrt_const: float,
) -> Tuple[np.ndarray, str]:
    """Apply variance‑stabilising transform. Returns transformed matrix and tag."""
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
    """Inverse of `_apply_transform` (values on the raw‑count scale)."""
    if tag == "log":
        # exp(z * libsize) - 1
        return np.expm1(X_tr * libsize_raw[:, None])
    # sqrt
    return np.square(X_tr) * libsize_raw[:, None]


def _row_normalize(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Row‑normalise to sum‑to‑one and return per‑cell library sizes."""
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
    """
    Keep original (row‑normalised) expression for entries clearly expressed
    (original_norm > thresh); re‑normalise afterwards.
    """
    mask = original_norm > thresh
    combined = np.where(mask, original_norm, denoised_norm)
    eps = 1e-12
    row_sums = combined.sum(axis=1, keepdims=True)
    return combined / np.maximum(row_sums, eps)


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
    Full denoising pipeline for a *single* variance‑stabilising transform.
    Returns a matrix on the raw‑count scale (same shape as X_raw).
    """
    eps = 1e-12
    rnd = check_random_state(random_state)

    # ---------------------------------------------------------
    # 0. Transform + row‑normalisation (no library‑size normalisation yet)
    # ---------------------------------------------------------
    X_tr, tag = _apply_transform(X_raw, transform, sqrt_const)
    X_norm, _ = _row_normalize(X_tr)       # rows sum to 1

    # ---------------------------------------------------------
    # 1. HVG selection (used for graph construction only)
    # ---------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # fall‑back: highest variance genes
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
    diff_op = graph.diff_op   # row‑stochastic sparse matrix

    # ---------------------------------------------------------
    # 3. Diffusion (t‑step) + Random‑walk‑with‑restart (RWR)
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

    weight_low = weight_low[None, :]  # broadcast over cells
    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # ---------------------------------------------------------
    # 6. (Optional) Preserve overall gene means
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
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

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
    libsize_raw = X_raw.sum(axis=1) + eps   # per‑cell original library size
    denoised = _inverse_transform(tag, combined_norm, libsize_raw, sqrt_const)

    # ---------------------------------------------------------
    # 11. Optional column‑wise rescaling to match original gene totals
    # ---------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_raw.sum(axis=0)
        den_gene_sum = denoised.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors[None, :]

    # ---------------------------------------------------------
    # 12. Conditional shrinkage of tiny positive entries
    # ---------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ---------------------------------------------------------
    # 13. Final per‑cell library‑size re‑normalisation (hard constraint)
    # ---------------------------------------------------------
    # Guarantees that each cell has exactly the original total count.
    cell_sums = denoised.sum(axis=1, keepdims=True)
    denoised = denoised * (libsize_raw[:, None] / np.maximum(cell_sums, eps))

    # ---------------------------------------------------------
    # 14. Enforce non‑negativity
    # ---------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    return denoised.astype(np.float64, copy=False)


def _denoise_transform_multi_iter(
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
    denoise_iters: int,
) -> np.ndarray:
    """
    Run `_denoise_one_transform` `denoise_iters` times, feeding the output of
    each iteration as the input for the next.  The final result is the plain
    average of all intermediate denoised matrices.
    """
    denoised_collect = []
    X_cur = X_raw
    for i in range(denoise_iters):
        if verbose:
            print(f"[magic_denoise] [{transform}] iteration {i + 1}/{denoise_iters}")
        den = _denoise_one_transform(
            X_raw=X_cur,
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
        denoised_collect.append(den)
        X_cur = den  # feed denoised result into next iteration
    # Simple averaging of all iterations (including the first)
    final = np.mean(denoised_collect, axis=0)
    return final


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
    rwr_alpha: float = 0.75,
    rwr_max_iter: int = 8,
    # post‑processing
    blend_alpha: float = 0.85,
    beta_shrink: float = 0.01,
    shrink_thresh: float = 0.2,
    scale_columns: bool = False,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.5,
    preserve_gene_means: bool = True,
    gene_mean_clip: float = 5.0,
    preserve_original_thresh: float = 0.001,
    transform: str = "both",               # {"sqrt","log","both"}
    denoise_iters: int = 2,                # number of iterative passes per transform
    verbose: bool = False,
    # legacy args (ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline with optional iterative refinement.

    The function keeps the original signature (extra kwargs are ignored) and
    returns a dense ``float64`` array of the same shape as the input.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & adaptive defaults
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)   # dense float32
    n_cells, n_genes = X_arr.shape

    # adaptive defaults (PBMC‑scale work‑horse values)
    if knn is None:
        knn = max(20, int(0.015 * n_cells))
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(2500, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)
    if lowrank_k is None:
        lowrank_k = max(30, int(0.03 * n_cells))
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
              "iters:", denoise_iters,
              "lowrank_method:", lowrank_method)

    # ------------------------------------------------------------------
    # 1️⃣  Run the pipeline for the requested transform(s)
    # ------------------------------------------------------------------
    if transform == "both":
        den_sqrt = _denoise_transform_multi_iter(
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
            scale_columns=scale_columns,
            column_scale_clip=column_scale_clip,
            beta_shrink=beta_shrink,
            shrink_thresh=shrink_thresh,
            preserve_original_thresh=preserve_original_thresh,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=verbose,
            denoise_iters=denoise_iters,
        )
        den_log = _denoise_transform_multi_iter(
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
            scale_columns=scale_columns,
            column_scale_clip=column_scale_clip,
            beta_shrink=beta_shrink,
            shrink_thresh=shrink_thresh,
            preserve_original_thresh=preserve_original_thresh,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=verbose,
            denoise_iters=denoise_iters,
        )
        denoised = 0.5 * (den_sqrt + den_log)
    else:
        if transform not in ("sqrt", "log"):
            raise ValueError("transform must be 'sqrt', 'log' or 'both'")
        denoised = _denoise_transform_multi_iter(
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
            denoise_iters=denoise_iters,
        )

    if verbose:
        print("[magic_denoise] Finished – returning matrix of shape", denoised.shape)

    return denoised
