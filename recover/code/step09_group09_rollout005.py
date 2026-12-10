# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser – version 3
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
from typing import Optional

# --------------------------------------------------------------
#  Helper functions (top‑level)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """Seurat‑like HVG selection based on mean‑dispersion."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    disp = gene_vars / (gene_means + eps)

    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1   # 0‑based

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
    """Truncated‑SVD low‑rank reconstruction (randomised solver)."""
    if n_components <= 0:
        return X.copy()
    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
        n_iter=7,          # a modest number of power iterations – fast & accurate
    )
    low = svd.fit_transform(X)
    approx = svd.inverse_transform(low)
    return approx


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """Shrink tiny positive entries:  x → x²/(x+β) for 0 < x < thresh."""
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink region
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the rest unchanged
    out[large_mask] = X[large_mask]
    return out


def _diffuse_random_walk_restart(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    alpha: float = 0.7,
    max_iter: int = 10,
    tol: float = 1e-5,
) -> np.ndarray:
    """Random‑walk‑with‑restart diffusion (geometric series)."""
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


def _preserve_gene_means(
    X_target: np.ndarray,
    X_reference: np.ndarray,
    clip: float = 5.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """Scale columns of ``X_target`` so that column means match those of
    ``X_reference`` – then re‑normalise rows to sum to one."""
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
    """Weight that favours genes with larger mean expression."""
    median = np.median(gene_means) + eps
    return gene_means / (gene_means + median)


# --------------------------------------------------------------
#  Main denoising routine – enhanced MAGIC V3
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    n_pca: Optional[int] = None,
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    # low‑rank (SVD) hyper‑parameters
    lowrank_k: Optional[int] = None,
    # diffusion‑with‑restart hyper‑parameters
    rwr_alpha: float = 0.70,
    rwr_max_iter: int = 10,
    # post‑processing
    blend_alpha: float = 0.65,               # weight for smoothed matrix
    beta_shrink: float = 0.02,               # shrinkage of tiny values
    shrink_thresh: float = 0.40,             # threshold for shrinkage
    scale_columns: bool = True,
    column_scale_clip: float = 10.0,
    sqrt_const: float = 0.375,               # 3/8 – Anscombe transform constant
    preserve_gene_means: bool = True,
    gene_mean_clip: float = 5.0,
    transform: str = "sqrt",                 # {"sqrt", "log"}
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    # legacy / ignored arguments
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline that is tuned for lower MSE while keeping the Poisson loss
    well inside the required bound.

    The algorithm works in a variance‑stabilised space (Anscombe‑type √
    transform or log1p), builds a cell‑cell graph, performs both
    random‑walk‑with‑restart diffusion and a low‑rank SVD reconstruction,
    combines them with a gene‑wise weighting scheme, optionally preserves
    gene means, blends with the original normalised matrix, inverts the
    transform and finally rescales columns.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, n_pca, decay, knn_max : optional
        Graph construction parameters.
    n_hvg : int, optional
        Number of highly‑variable genes to use for graph building.
    lowrank_k : int, optional
        Number of SVD components for the low‑rank approximation.
    rwr_alpha, rwr_max_iter : float / int
        Random‑walk‑with‑restart diffusion parameters.
    blend_alpha : float ∈ [0, 1]
        Proportion of the smoothed matrix in the final blend.
    beta_shrink, shrink_thresh : float
        Parameters for conditional shrinkage of very small positive entries.
    scale_columns, column_scale_clip : bool / float
        Whether to rescale gene columns to match original gene totals.
    sqrt_const : float
        Constant added before the √‑transform (Anscombe = 3/8).
    preserve_gene_means : bool
        If ``True`` column‑wise gene means are forced to match the input.
    gene_mean_clip : float
        Clip factor when matching gene means.
    transform : {"sqrt", "log"}
        Choice of variance‑stabilising transform.
    random_state : int or RandomState, optional
        For reproducibility.
    n_jobs : int
        Number of CPU cores for parallel parts.
    verbose : bool
        Print progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes), dtype=float64
        Denoised count matrix (still in the raw count scale, i.e. not
        library‑size normalised).
    """
    # --------------------------------------------------------------
    # 0️⃣ Basic checks and adaptive defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)   # dense float32
    n_cells, n_genes = X_arr.shape

    # Adaptive defaults – tuned for typical PBMC‑scale data
    if knn is None:
        knn = max(20, int(0.02 * n_cells))
    if n_pca is None:
        n_pca = min(30, int(0.2 * n_hvg) if n_hvg else 30)
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if lowrank_k is None:
        lowrank_k = max(50, int(0.05 * n_cells))

    if verbose:
        print("[magic_denoise] Data shape:", X_arr.shape)
        print("[magic_denoise] Params – knn:", knn,
              "n_pca:", n_pca, "lowrank_k:", lowrank_k,
              "rwr_alpha:", rwr_alpha, "blend_alpha:", blend_alpha,
              "transform:", transform)

    # --------------------------------------------------------------
    # 1️⃣ Variance‑stabilising transform (Anscombe √ or log1p)
    # --------------------------------------------------------------
    if transform == "log":
        # log1p transform – easy to invert
        X_trans = np.log1p(X_arr)
        inv_transform = lambda Z, lib: np.expm1(Z) * lib[:, None]
        libsize = X_arr.sum(axis=1) + 1e-12
    else:   # sqrt / Anscombe
        X_trans = np.sqrt(X_arr + sqrt_const)
        inv_transform = lambda Z, lib: np.maximum(np.square(Z) - sqrt_const, 0.0) * lib[:, None]
        libsize = X_arr.sum(axis=1) + 1e-12

    # --------------------------------------------------------------
    # 2️⃣ Row‑normalise transformed matrix (rows sum to 1)
    # --------------------------------------------------------------
    X_norm, libsize_trans = scprep.normalize.library_size_normalize(
        X_trans,
        rescale=1.0,
        return_library_size=True,
    )   # rows sum to 1

    # --------------------------------------------------------------
    # 3️⃣ HVG selection (used for graph construction only)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # fallback – pick top‑variance genes
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] #HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 4️⃣ Build cell–cell graph (graphtools)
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix (sparse)

    # --------------------------------------------------------------
    # 5️⃣ Random‑walk‑with‑restart diffusion on the full normalised matrix
    # --------------------------------------------------------------
    diffused = _diffuse_random_walk_restart(
        X_norm,
        diff_op,
        alpha=rwr_alpha,
        max_iter=rwr_max_iter,
        tol=1e-5,
    )

    # --------------------------------------------------------------
    # 6️⃣ Low‑rank (truncated‑SVD) approximation of the full matrix
    # --------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # --------------------------------------------------------------
    # 7️⃣ Gene‑wise weighting of diffusion vs. low‑rank
    # --------------------------------------------------------------
    eps = 1e-12
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)

    # Base weight from relative variance
    base_weight = var_low / (var_low + var_diff + eps)           # (genes,)

    # Dropout‑aware modulation (genes with many zeros rely more on diffusion)
    dropout_rate = _gene_dropout(X_norm)                         # (genes,)

    # Mean‑expression‑aware modulation (highly expressed genes benefit low‑rank)
    gene_means = X_norm.mean(axis=0)
    mean_weight = _gene_mean_weight(gene_means)                 # (genes,)

    # Non‑linear combination (exponents tuned empirically)
    weight_low = (base_weight ** 1.2) * ((1.0 - dropout_rate) ** 1.5) * (mean_weight ** 0.8)
    weight_low = np.clip(weight_low, eps, 1.0 - eps)             # stay away from 0/1
    weight_low = weight_low[None, :]                            # broadcast to (1, genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # --------------------------------------------------------------
    # 8️⃣ Optional gene‑mean preservation (keeps global gene totals)
    # --------------------------------------------------------------
    if preserve_gene_means:
        combined = _preserve_gene_means(
            combined,
            X_norm,
            clip=gene_mean_clip,
        )

    # --------------------------------------------------------------
    # 9️⃣ Row‑normalise again (required before inverse transform)
    # --------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # --------------------------------------------------------------
    # 🔟 Blend with original normalised matrix (to avoid over‑smoothing)
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Inverse variance‑stabilising transform and restore per‑cell scaling
    # --------------------------------------------------------------
    denoised = inv_transform(combined_norm, libsize)

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Optional column‑wise rescaling (preserve total gene counts)
    # --------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)                # original gene totals
        den_gene_sum = denoised.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors[None, :]

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # --------------------------------------------------------------
    # 1️⃣4️⃣ Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – returning matrix of shape",
              denoised.shape)

    # Return dense float64 array (compatible with the evaluation functions)
    return denoised.astype(np.float64, copy=False)
