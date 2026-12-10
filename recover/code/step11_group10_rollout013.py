# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser – version 5
# --------------------------------------------------------------
#  Author:  OpenAI – 2026‑12‑10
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
#  1️⃣ Helper functions (top‑level)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """Seurat‑like HVG selection based on dispersion."""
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
    """Low‑rank reconstruction using truncated SVD."""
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
    """Low‑rank reconstruction using non‑negative matrix factorisation."""
    if n_components <= 0:
        return X.copy()
    nmf = NMF(
        n_components=n_components,
        init="nndsvda",
        solver="mu",
        max_iter=300,
        random_state=random_state,
        alpha=0.0,
        l1_ratio=0.0,
    )
    W = nmf.fit_transform(np.maximum(X, 0.0))
    H = nmf.components_
    approx = np.dot(W, H)
    return approx


def _apply_transform(
    X: np.ndarray,
    transform: str,
    sqrt_const: float,
) -> Tuple[np.ndarray, str]:
    """Apply a variance‑stabilising transform."""
    if transform == "log":
        return np.log1p(X), "log"
    if transform == "sqrt":
        return np.sqrt(X + sqrt_const), "sqrt"
    raise ValueError("transform must be 'log' or 'sqrt'")


def _inverse_transform(
    tag: str,
    X_tr: np.ndarray,
    libsize_raw: np.ndarray,
    sqrt_const: float,
) -> np.ndarray:
    """Inverse of the VST – back to a raw‑count‑like scale."""
    if tag == "log":
        # X_tr is on the (log1p) scale after row‑normalisation.
        # Undo the row‑normalisation by multiplying with the original lib‑size.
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


def _diffuse_power(data: np.ndarray, diff_op: sp.spmatrix, t: int) -> np.ndarray:
    """Apply the diffusion operator `t` times (t ≥ 1)."""
    cur = data
    for _ in range(t):
        cur = diff_op.dot(cur)
    return cur.astype(np.float64, copy=False)


def _diffuse_random_walk_restart(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    alpha: float = 0.8,
    max_iter: int = 8,
    tol: float = 1e-5,
) -> np.ndarray:
    """Random‑walk‑with‑restart diffusion."""
    cur = data.astype(np.float32, copy=True)
    const = (1.0 - alpha) * data
    for _ in range(max_iter):
        nxt = diff_op.dot(cur)
        nxt = alpha * nxt + const
        if np.max(np.abs(nxt - cur)) < tol:
            cur = nxt
            break
        cur = nxt
    return cur.astype(np.float64, copy=False)


def _gene_dropout(X_norm: np.ndarray) -> np.ndarray:
    """Fraction of zeros per gene (on a row‑normalised matrix)."""
    return (X_norm == 0).mean(axis=0)


def _gene_mean_weight(gene_means: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Weight that favours genes with larger mean expression."""
    median = np.median(gene_means) + eps
    return gene_means / (gene_means + median)


def _gene_weight_low(
    var_low: np.ndarray,
    var_diff: np.ndarray,
    dropout: np.ndarray,
    gene_means: np.ndarray,
    eps: float = 1e-12,
    gamma: float = 1.0,
    delta: float = 0.8,
) -> np.ndarray:
    """
    Per‑gene weight for the low‑rank component.
    Larger `gamma` makes the variance‑ratio term more decisive;
    larger `delta` penalises high dropout more strongly.
    """
    base = var_low / (var_low + var_diff + eps)
    base = np.power(base, gamma)
    dropout_mod = 1.0 - np.power(dropout, delta)
    mean_w = _gene_mean_weight(gene_means, eps=eps)
    weight_low = base * dropout_mod * mean_w
    return np.clip(weight_low, eps, 1.0 - eps)


def _preserve_original(combined_norm: np.ndarray,
                       original_norm: np.ndarray,
                       thresh: float = 0.001) -> np.ndarray:
    """
    Keep the original (row‑normalised) entry wherever it is clearly
    expressed (original_norm > thresh). Afterwards rows are renormalised.
    """
    mask = original_norm > thresh
    combined = np.where(mask, original_norm, combined_norm)

    eps = 1e-12
    row_sums = combined.sum(axis=1, keepdims=True)
    combined /= np.maximum(row_sums, eps)
    return combined


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 0.5,
) -> np.ndarray:
    """Shrink tiny positive entries (0 < x < thresh) with x²/(x+β)."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    small = pos & (X < thresh)
    large = pos & ~small
    out = np.zeros_like(X, dtype=np.float64)
    xs = X[small]
    out[small] = xs * xs / (xs + beta)
    out[large] = X[large]
    return out


def _preserve_row_sums(denoised: np.ndarray,
                       original_row_sum: np.ndarray,
                       eps: float = 1e-12) -> np.ndarray:
    """Rescale each cell so that its total count equals the original library size."""
    cur_sum = denoised.sum(axis=1)
    scale = original_row_sum / (cur_sum + eps)
    return denoised * scale[:, None]


# --------------------------------------------------------------
#  2️⃣ Core routine for a single VST (log or sqrt)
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
    Full pipeline for one variance‑stabilising transform.
    Returns a matrix on the raw‑count scale.
    """
    eps = 1e-12
    rnd = check_random_state(random_state)

    # ---------------------------------------------------------
    # 0. Transform + row‑normalisation (VST → ∑=1 rows)
    # ---------------------------------------------------------
    X_tr, tag = _apply_transform(X_raw, transform, sqrt_const)
    X_norm, _ = _row_normalize(X_tr)

    # ---------------------------------------------------------
    # 1. HVG selection (used only for graph construction)
    # ---------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    X_graph = X_norm[:, hvgs]

    # ---------------------------------------------------------
    # 2. Build the cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op                # row‑stochastic sparse matrix

    # ---------------------------------------------------------
    # 3. Diffusion + random‑walk‑with‑restart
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
    # 4. Low‑rank reconstruction (SVD or NMF)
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
        gamma=1.0,
        delta=0.8,
    )   # (genes,)

    weight_low = weight_low[None, :]   # broadcast to cells
    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # ---------------------------------------------------------
    # 6. Optional gene‑mean preservation (column‑wise)
    # ---------------------------------------------------------
    if preserve_gene_means:
        mu_ref = X_norm.mean(axis=0)
        mu_comb = combined.mean(axis=0)
        scale = mu_ref / (mu_comb + eps)
        scale = np.clip(scale, 1.0 / gene_mean_clip, gene_mean_clip)
        combined = combined * scale[None, :]

        # re‑normalise rows after column scaling
        row_sums = combined.sum(axis=1, keepdims=True)
        combined = combined / np.maximum(row_sums, eps)

    # ---------------------------------------------------------
    # 7. Row‑normalise again (required before inverse VST)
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
    # 10. Inverse VST → raw‑count‑like space
    # ---------------------------------------------------------
    libsize_raw = X_raw.sum(axis=1) + eps
    denoised = _inverse_transform(tag, combined_norm, libsize_raw, sqrt_const)

    # ---------------------------------------------------------
    # 11. (Optional) Rescale each cell to its original library size
    # ---------------------------------------------------------
    denoised = _preserve_row_sums(denoised, libsize_raw, eps=eps)

    # ---------------------------------------------------------
    # 12. Optional column‑wise scaling to match original gene totals
    # ---------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_raw.sum(axis=0)
        den_gene_sum = denoised.sum(axis=0) + eps
        col_scale = raw_gene_sum / den_gene_sum
        col_scale = np.clip(col_scale, 1.0 / column_scale_clip,
                            column_scale_clip)
        denoised = denoised * col_scale[None, :]

    # ---------------------------------------------------------
    # 13. Shrink tiny positive values
    # ---------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ---------------------------------------------------------
    # 14. Ensure non‑negativity
    # ---------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    return denoised.astype(np.float64, copy=False)


# --------------------------------------------------------------
#  3️⃣ Public API – magic_denoise
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # Graph / diffusion hyper‑parameters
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
    # Low‑rank approximation
    lowrank_k: Optional[int] = None,
    lowrank_method: str = "svd",            # {"svd","nmf"}
    # Random‑walk‑with‑restart
    rwr_alpha: float = 0.85,
    rwr_max_iter: int = 10,
    # Post‑processing
    blend_alpha: float = 0.95,
    beta_shrink: float = 0.10,
    shrink_thresh: float = 0.5,
    scale_columns: bool = False,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.5,
    preserve_gene_means: bool = False,
    gene_mean_clip: float = 5.0,
    preserve_original_thresh: float = 0.001,
    transform: str = "both",                # {"sqrt","log","both"}
    verbose: bool = False,
    # Legacy/ignored arguments – kept for backward compatibility
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : optional
        Graph‑construction and diffusion hyper‑parameters.
    n_hvg, hvg_method : optional
        Number and method of highly‑variable‑gene selection (only for graph).
    lowrank_k, lowrank_method : optional
        Low‑rank approximation dimensionality and algorithm.
    rwr_alpha, rwr_max_iter : float / int
        Random‑walk‑with‑restart parameters.
    blend_alpha : float ∈ [0, 1]
        Weight of the denoised signal when blending with the original normalised matrix.
    beta_shrink, shrink_thresh : float
        Aggressive shrinkage of tiny positive entries (helps Poisson loss).
    scale_columns, column_scale_clip : bool / float
        Whether to rescale gene columns so that column sums match the raw data.
    sqrt_const : float
        Constant added before the √‑transform (Anscombe‑like).
    preserve_gene_means, gene_mean_clip : bool / float
        If ``True`` force column‑wise gene means to match the input.
    preserve_original_thresh : float
        Threshold (on row‑normalised data) above which the original value is kept unchanged.
    transform : {"sqrt","log","both"}
        Run the chosen variance‑stabilising transform (or both and average).
    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes), dtype=float64
        Denoised count matrix on the raw‑count scale.
    """
    # ---------------------------------------------------------
    # 0️⃣ Basic sanity checks & adaptive defaults
    # ---------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # Adaptive defaults (tuned for typical PBMC data)
    if knn is None:
        knn = max(30, int(0.025 * n_cells))
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if lowrank_k is None:
        lowrank_k = max(100, int(0.06 * n_cells))
    if t < 1:
        t = 1
    if lowrank_method not in ("svd", "nmf"):
        raise ValueError("lowrank_method must be 'svd' or 'nmf'")
    if transform not in ("sqrt", "log", "both"):
        raise ValueError("transform must be 'sqrt', 'log' or 'both'")

    if verbose:
        print("[magic_denoise] Data shape:", X_arr.shape)
        print("[magic_denoise] Params → knn:", knn,
              "n_pca:", n_pca,
              "lowrank_k:", lowrank_k,
              "t:", t,
              "transform:", transform,
              "lowrank_method:", lowrank_method)

    # ---------------------------------------------------------
    # 1️⃣ Run the denoiser for the requested transform(s)
    # ---------------------------------------------------------
    if transform == "both":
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
            scale_columns=scale_columns,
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
            scale_columns=scale_columns,
            column_scale_clip=column_scale_clip,
            beta_shrink=beta_shrink,
            shrink_thresh=shrink_thresh,
            preserve_original_thresh=preserve_original_thresh,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=verbose,
        )
        denoised = 0.5 * (denoised_sqrt + denoised_log)
    else:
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
