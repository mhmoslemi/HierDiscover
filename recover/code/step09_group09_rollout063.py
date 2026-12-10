# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser – version 3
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
from sklearn.decomposition import TruncatedSVD
from typing import Optional, Tuple

# --------------------------------------------------------------
#  Helper functions (top‑level)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """Seurat‑like highly‑variable‑gene (HVG) selection based on the
    mean–dispersion relationship.

    Parameters
    ----------
    X : np.ndarray
        Gene‑wise matrix (cells × genes) – already normalised (e.g. log‑CPM).
    n_hvg : int
        Number of HVGs to keep.  If ``None`` or non‑positive, all genes are kept.
    n_bins : int, default 20
        Number of bins used to compute per‑bin dispersion z‑scores.

    Returns
    -------
    np.ndarray
        Column indices of the selected HVGs.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X.shape[1]:
        return np.arange(X.shape[1])

    eps = 1e-12
    gene_means = np.mean(X, axis=0)
    gene_vars = np.var(X, axis=0)

    # raw dispersion
    disp = gene_vars / (gene_means + eps)

    # bin by log‑mean
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1   # 0‑based

    # z‑score dispersion within each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # keep top‑n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """Truncated‑SVD low‑rank reconstruction (randomised algorithm)."""
    if n_components <= 0:
        return X.copy()
    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
        n_iter=7,          # default power‑iterations – fast but accurate enough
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
    x → x²/(x+β). Zero stays zero.
    The function works in‑place where possible.
    """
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
    alpha: float = 0.75,
    max_iter: int = 8,
    tol: float = 1e-5,
) -> np.ndarray:
    """Random‑walk‑with‑restart diffusion (geometric series):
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


def _gene_dropout(X: np.ndarray) -> np.ndarray:
    """Per‑gene dropout rate (fraction of zeros) on a matrix."""
    zero_mask = X == 0
    dropout = zero_mask.mean(axis=0)   # shape (genes,)
    return dropout.astype(np.float64)


def _gene_mean_weight(
    gene_means: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Weight in (0, 1] that favours genes with larger mean expression.
    The median mean gives a weight of ≈0.5."""
    median = np.median(gene_means) + eps
    return gene_means / (gene_means + median)


def _preserve_gene_means(
    X_target: np.ndarray,
    X_reference: np.ndarray,
    clip: float = 5.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """Scale columns of ``X_target`` so that column means match those of
    ``X_reference`` (used before the final inverse transform)."""
    mu_ref = X_reference.mean(axis=0)
    mu_tar = X_target.mean(axis=0)
    scale = mu_ref / (mu_tar + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    X_target = X_target * scale[None, :]
    # re‑normalise rows to unit sum (required before inverse transform)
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
    # diffusion‑with‑restart hyper‑parameters
    rwr_alpha: float = 0.75,
    rwr_max_iter: int = 8,
    # post‑processing
    blend_alpha: float = 0.80,               # blend more of the original matrix
    beta_shrink: float = 0.05,               # stronger shrinkage of tiny values
    shrink_thresh: float = 0.3,              # lower threshold – remove more sub‑unit counts
    scale_columns: bool = True,
    column_scale_clip: float = 5.0,
    preserve_gene_means: bool = True,
    gene_mean_clip: float = 5.0,
    # internal constants
    target_sum: float = 1e4,                 # the library‑size normalisation used by the evaluator
    verbose: bool = False,
    # legacy arguments (ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a LOG‑CPM‑centred
    MAGIC‑style pipeline.

    The routine follows the “reverse normalisation” trick that is
    essential for the Poisson loss: denoising is performed in the
    log‑CPM space (exactly the space used by the evaluator), the result
    is transformed back to a linear count scale, and only then are the
    usual library‑size normalisations applied for downstream analysis.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (sparse or dense).

    knn, n_pca, decay, knn_max, random_state, n_jobs : optional
        Graph construction hyper‑parameters.
    n_hvg : int, optional
        Number of highly‑variable genes used for graph building.
    lowrank_k : int, optional
        Number of SVD components for the low‑rank reconstruction.
        If ``None`` the value is set to ``max(30, int(0.03 * n_cells))``.
    rwr_alpha, rwr_max_iter : float / int
        Random‑walk‑with‑restart diffusion parameters.
    blend_alpha : float ∈ [0, 1]
        How much weight the diffusion / low‑rank result receives vs. the
        original normalised matrix (higher = more smoothing).
    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small positive
        entries.
    scale_columns : bool
        Rescale gene columns to match original gene totals (helps a
        little with Poisson loss).
    column_scale_clip : float
        Clip factor when matching gene means.
    preserve_gene_means : bool
        If ``True`` column‑wise gene means are forced to match the input
        (after diffusion/low‑rank but before inverse transform).
    gene_mean_clip : float
        Clip factor when matching gene means.
    target_sum : float, default 1e4
        Library‑size to which the evaluator normalises each cell.
    verbose : bool
        Print progress information.
    **kwargs
        Ignored – kept for backwards compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes), dtype=float64
        Denoised count matrix (still in the raw‑count scale, i.e. not
        library‑size normalised).
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks and defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float32 (the data sizes used in the challenge fit comfortably in memory)
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape
    eps = 1e-12

    # Adaptive defaults
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    if n_pca is None:
        n_pca = min(30, n_hvg if n_hvg is not None else 30)
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.20 * n_genes))
    if lowrank_k is None:
        lowrank_k = max(30, int(0.04 * n_cells))

    if verbose:
        print("[magic_denoise] Data shape:", X_arr.shape)
        print("[magic_denoise] Params – knn:", knn,
              "n_pca:", n_pca,
              "lowrank_k:", lowrank_k,
              "rwr_alpha:", rwr_alpha,
              "blend_alpha:", blend_alpha,
              "target_sum:", target_sum)

    # --------------------------------------------------------------
    # 1️⃣  From raw counts to log‑CPM (the exact space used by the evaluator)
    # --------------------------------------------------------------
    # library sizes (raw counts per cell)
    libsize = X_arr.sum(axis=1) + eps                 # shape (cells,)
    # CPM – counts per 10 000 reads
    cpm = X_arr / libsize[:, None] * target_sum      # shape (cells, genes)
    # log1p‑CPM – the target space for diffusion / low‑rank
    Y = np.log1p(cpm).astype(np.float32, copy=False)  # (cells, genes)

    # --------------------------------------------------------------
    # 2️⃣  HVG selection (used only for graph construction)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(Y, n_hvg)
    else:
        # fallback – simple variance ranking
        if n_hvg is None or n_hvg >= Y.shape[1]:
            hvgs = np.arange(Y.shape[1])
        else:
            variances = np.var(Y, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] #HVGs selected:", hvgs.size)

    Y_graph = Y[:, hvgs]   # genes used for the neighbour graph

    # --------------------------------------------------------------
    # 3️⃣  Build cell–cell graph (graphtools) on the HVGs
    # --------------------------------------------------------------
    graph = graphtools.Graph(
        Y_graph,
        n_pca=n_pca if Y_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                     # sparse row‑stochastic matrix

    # --------------------------------------------------------------
    # 4️⃣  Random‑walk‑with‑restart diffusion on the *full* log‑CPM matrix
    # --------------------------------------------------------------
    diffused = _diffuse_random_walk_restart(
        Y,
        diff_op,
        alpha=rwr_alpha,
        max_iter=rwr_max_iter,
        tol=1e-5,
    )

    # --------------------------------------------------------------
    # 5️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # --------------------------------------------------------------
    lowrank = _lowrank_approximation(
        Y,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # --------------------------------------------------------------
    # 6️⃣  Gene‑wise weighting of diffusion vs. low‑rank
    # --------------------------------------------------------------
    var_low = np.var(lowrank, axis=0)          # (genes,)
    var_diff = np.var(diffused, axis=0)

    # Base weight – split variance between the two representations
    base_weight = var_low / (var_low + var_diff + eps)   # (genes,)

    # Dropout‑aware modulation (genes with many zeros rely more on diffusion)
    dropout_rate = _gene_dropout(Y)                       # (genes,)

    # Mean‑expression‑aware modulation (high‑expressed genes favour low‑rank)
    gene_means = Y.mean(axis=0)
    mean_weight = _gene_mean_weight(gene_means)          # (genes,)

    # Final per‑gene low‑rank weight
    weight_low = base_weight * (1.0 - dropout_rate) * mean_weight
    weight_low = np.clip(weight_low, eps, 1.0 - eps)      # keep away from 0/1 extremes
    weight_low = weight_low[None, :]                     # broadcast to (1, genes)

    # Blend diffusion and low‑rank according to the gene‑wise weight
    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # --------------------------------------------------------------
    # 7️⃣  Optional gene‑mean preservation (keeps global gene totals)
    # --------------------------------------------------------------
    if preserve_gene_means:
        combined = _preserve_gene_means(
            combined,
            Y,
            clip=gene_mean_clip,
        )

    # --------------------------------------------------------------
    # 8️⃣  Blend with the original normalised matrix (to avoid over‑smoothing)
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        combined = blend_alpha * combined + (1.0 - blend_alpha) * Y

    # --------------------------------------------------------------
    # 9️⃣  Inverse transformation back to raw counts
    # --------------------------------------------------------------
    # From log‑CPM → CPM
    CPM_est = np.expm1(combined)                     # still shape (cells, genes)

    # Ensure non‑negativity before the next scaling step
    np.maximum(CPM_est, 0, out=CPM_est)

    # Re‑scale each cell to its original library size.
    #   counts = CPM * ( original_libsize / ΣCPM )
    row_sum_cpm = CPM_est.sum(axis=1, keepdims=True) + eps
    scaling_factor = libsize[:, None] / row_sum_cpm   # shape (cells,1)
    denoised = CPM_est * scaling_factor               # raw‑count scale

    # --------------------------------------------------------------
    # 🔟  Optional column‑wise rescaling (preserve total gene counts)
    # --------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)                     # original gene totals
        den_gene_sum = denoised.sum(axis=0) + eps
        scale_factors = raw_gene_sum / den_gene_sum
        scale_factors = np.clip(scale_factors,
                                1.0 / column_scale_clip,
                                column_scale_clip)
        denoised = denoised * scale_factors[None, :]

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Numerical safety – enforce non‑negativity and correct dtype
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – returning matrix of shape",
              denoised.shape)

    # Return dense float64 array (compatible with the evaluation functions)
    return denoised.astype(np.float64, copy=False)
