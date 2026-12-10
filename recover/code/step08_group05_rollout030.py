# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (compatible with the evaluation)
# --------------------------------------------------------------
#  Author:  OpenAI – 2024‑12‑10 (enhanced for lower MSE)
#  Requirements: numpy, scipy, scprep, graphtools, scanpy,
#                scikit‑learn, anndata, sklearn
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD, NMF
from typing import Optional
import warnings


# --------------------------------------------------------------
#  Helper functions (top‑level)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Simple Seurat‑like highly‑variable‑gene (HVG) selection based on
    mean‑dispersion (log‑mean binning). Returns column indices of selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # raw dispersion (variance/mean)
    disp = gene_vars / (gene_means + eps)

    # bin by log10(mean)
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

    # z‑score dispersion within each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # keep top n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _lowrank_approximation_svd(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Truncated‑SVD low‑rank reconstruction (may produce negative values).
    """
    if n_components <= 0:
        return X.copy()
    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
        n_iter=5,
    )
    low = svd.fit_transform(X)
    approx = svd.inverse_transform(low)
    return approx


def _lowrank_approximation_nmf(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Non‑negative matrix factorisation low‑rank reconstruction.
    Guarantees a non‑negative approximation.
    """
    if n_components <= 0:
        return X.copy()
    # NMF works best on float64; cast to that temporarily
    X64 = X.astype(np.float64, copy=False)
    model = NMF(
        n_components=n_components,
        init='nndsvda',
        solver='cd',
        beta_loss='frobenius',
        max_iter=300,
        random_state=random_state,
        tol=1e-4,
    )
    # Suppress convergence warnings for speed – they are harmless here
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        W = model.fit_transform(X64)
        H = model.components_
    approx = np.dot(W, H)
    return approx.astype(np.float32, copy=False)


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
    method: str = "nmf",
) -> np.ndarray:
    """
    Wrapper that selects the low‑rank method.
    """
    method = method.lower()
    if method == "svd":
        return _lowrank_approximation_svd(X, n_components, random_state)
    # default to NMF
    return _lowrank_approximation_nmf(X, n_components, random_state)


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """
    For 0 < x < thresh apply   x → x²/(x+β);   zeros stay zero.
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


def _diffuse_random_walk_restart(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    alpha: float = 0.6,
    max_iter: int = 12,
    tol: float = 1e-5,
) -> np.ndarray:
    """
    Random‑walk‑with‑restart diffusion (geometric series):
        Y ← (1‑α)·X + α·P·Y   until convergence.
    Returns the steady‑state smoothed matrix.
    """
    cur = data.astype(np.float32, copy=True)
    const_part = (1.0 - alpha) * data

    for _ in range(max_iter):
        nxt = diff_op.dot(cur)                # sparse·dense → dense
        nxt = alpha * nxt + const_part
        if np.max(np.abs(nxt - cur)) < tol:
            cur = nxt
            break
        cur = nxt

    return cur.astype(np.float64, copy=False)


def _gene_dropout(X_norm: np.ndarray) -> np.ndarray:
    """
    Compute per‑gene dropout rates (fraction of zero entries) on a
    row‑normalised matrix (rows sum to 1).
    """
    zero_mask = X_norm == 0
    dropout = zero_mask.mean(axis=0)  # shape (genes,)
    return dropout.astype(np.float64)


def _preserve_gene_means(
    X_target: np.ndarray,
    X_reference: np.ndarray,
    clip: float = 5.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Scale columns of `X_target` so that column means match those of
    `X_reference`. Columns are then re‑normalised to unit row‑sums.
    """
    mu_ref = X_reference.mean(axis=0)
    mu_tar = X_target.mean(axis=0)
    scale = mu_ref / (mu_tar + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    X_target = X_target * scale[None, :]

    # renormalise rows to sum to one (required before downstream steps)
    row_sums = X_target.sum(axis=1, keepdims=True)
    X_target = X_target / np.maximum(row_sums, eps)
    return X_target


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    t: Optional[int] = None,                # kept for backward compatibility only
    n_pca: Optional[int] = None,
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    # low‑rank (SVD / NMF) hyper‑parameters
    lowrank_k: int = 60,
    lowrank_method: str = "nmf",            # “nmf” (default) or “svd”
    # diffusion‑with‑restart hyper‑parameters
    rwr_alpha: float = 0.6,
    rwr_max_iter: int = 12,
    # gene‑wise weighting
    dropout_exponent: float = 2.0,
    # post‑processing
    blend_alpha: float = 0.7,
    beta_shrink: float = 0.01,
    shrink_thresh: float = 0.3,
    scale_columns: bool = False,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.375,              # 3/8 – Anscombe VST constant
    preserve_gene_means: bool = True,
    gene_mean_clip: float = 5.0,
    verbose: bool = False,
    # legacy arguments (ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline.

    The workflow follows the “reversed normalisation” trick that is essential
    for a good Poisson loss:
        1️⃣  √‑variance‑stabilising transform (Anscombe)
        2️⃣  Row‑normalisation in √‑space
        3️⃣  Graph construction on HVGs → diffusion (random‑walk‑with‑restart)
        4️⃣  Low‑rank NMF (or SVD) reconstruction
        5️⃣  Gene‑wise weighting of the two reconstructions (variance + dropout)
        6️⃣  Optional preservation of gene‑wise means
        7️⃣  Row‑renormalisation → blending with the original matrix
        8️⃣  Inverse √‑transform & rescaling to original library sizes
        9️⃣  Optional column‑wise scaling & conditional shrinkage of tiny values
        🔟  Clip negatives → final denoised counts (float64)

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64, same shape as input).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks and defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert input to dense float32 (memory‑friendly) and keep original shape
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # Dynamic defaults tuned for a typical PBMC dataset
    if knn is None:
        knn = max(30, int(0.03 * n_cells))          # a bit larger than the original
    if t is None:
        t = 3                                        # kept for compatibility only
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "decay:", decay, "n_pca:", n_pca,
              "lowrank_k:", lowrank_k, "lowrank_method:", lowrank_method,
              "rwr_alpha:", rwr_alpha)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows → 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # each row now sums to 1; libsize_sqrt = Σ√(X + c) per cell

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (graph construction only)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # simple variance ranking fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] #HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (fast PCA internally)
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Random‑walk‑with‑restart diffusion
    # ------------------------------------------------------------------
    diffused = _diffuse_random_walk_restart(
        X_norm,
        diff_op,
        alpha=rwr_alpha,
        max_iter=rwr_max_iter,
        tol=1e-5,
    )

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank reconstruction (NMF by default)
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
        method=lowrank_method,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Gene‑wise weighting of diffusion vs. low‑rank (dropout‑aware)
    # ------------------------------------------------------------------
    eps = 1e-12
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)

    # Base weight derived from relative variance (higher variance → more trust in low‑rank)
    base_weight = var_low / (var_low + var_diff + eps)          # (genes,)

    # Modulate by dropout: stronger penalty for high‑dropout genes
    dropout_rate = _gene_dropout(X_norm)                       # (genes,)
    weight_low = base_weight * ((1.0 - dropout_rate) ** dropout_exponent)
    weight_low = np.clip(weight_low, eps, 1.0 - eps)           # keep within (0,1)
    weight_low = weight_low[None, :]                           # shape (1, genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑mean preservation (keeps global gene totals)
    # ------------------------------------------------------------------
    if preserve_gene_means:
        combined = _preserve_gene_means(
            combined,
            X_norm,
            clip=gene_mean_clip,
        )

    # ------------------------------------------------------------------
    # 9️⃣  Re‑normalise rows (required before inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # ------------------------------------------------------------------
    # 🔟  Optional blending with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    # combined_norm lives in the *normalized* sqrt‑space.
    # Undo the sqrt‑transform (square) and rescale with the original
    # Σ√(X + c) per cell.
    denoised = np.square(combined_norm)            # (√‑space)² ≈ raw counts + c
    denoised = denoised * libsize_sqrt[:, None]    # broadcast to rows

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)
        den_gene_sum = denoised.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors[None, :]

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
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

    # Return dense float64 array (same shape as the input)
    return denoised.astype(np.float64, copy=False)
