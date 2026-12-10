# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (log‑space variant)
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from typing import Optional, Any


# --------------------------------------------------------------
#  Helper functions (top‑level)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on
    mean‑dispersion on the supplied matrix ``X`` (genes in columns).

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Matrix on which to compute means and dispersions.
    n_hvg : int
        Number of genes to return. If ``None`` or ≤0 a full range is returned.
    n_bins : int, default 20
        Number of bins used to compute within‑bin z‑scores.

    Returns
    -------
    hvgs : np.ndarray (n_hvg,)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X.shape[1]:
        return np.arange(X.shape[1])

    eps = 1e-12
    gene_means = np.mean(X, axis=0)
    gene_vars = np.var(X, axis=0)

    # raw dispersion
    disp = gene_vars / (gene_means + eps)

    # bin by log10‑mean
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

    # z‑score within each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # take top‑n_hvg by z‑score
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Truncated SVD low‑rank reconstruction of ``X``.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Input matrix.
    n_components : int
        Number of singular vectors to retain.
    random_state : int | None
        RNG seed for the randomized SVD.

    Returns
    -------
    approx : np.ndarray, shape (n_cells, n_genes)
        Low‑rank approximation.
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


def _diffuse_weighted_average_including_self(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
) -> np.ndarray:
    """
    Uniform average of the original matrix and the first ``n_iter`` diffusion
    steps.  This adds the identity (i = 0) term to the averaging scheme used
    by the baseline implementation (which only averaged the diffusion steps).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Matrix to be diffused.
    diff_op : sp.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    n_iter : int
        Number of diffusion steps to apply.

    Returns
    -------
    averaged : np.ndarray, shape (n_cells, n_genes)
        Uniformly averaged matrix (original + all intermediate states).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    weighted_sum = cur.copy()          # i = 0 (identity)
    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)        # one diffusion step
        weighted_sum += cur
    return weighted_sum / (n_iter + 1)


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """
    Conditional shrinkage of values in the interval (0, ``thresh``):
    ``x → x²/(x + β)``.  Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray
        Input matrix (non‑negative).
    beta : float
        Shrinkage constant.
    thresh : float, default 1.0
        Upper bound for the region where shrinkage is applied.

    Returns
    -------
    out : np.ndarray
        Shrunk matrix with the same shape as ``X``.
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
    blend_alpha: float = 0.9,        # how much of the denoised matrix to keep
    beta_shrink: float = 0.03,
    shrink_thresh: float = 1.0,
    scale_columns: bool = False,
    column_scale_clip: float = 5.0,
    verbose: bool = False,
    # legacy arguments (kept for API compatibility – ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline that works in log‑space (better aligned with the MSE evaluation
    metric) while still satisfying the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, decay, knn_max : int / float, optional
        Graph‑construction and diffusion hyper‑parameters.  If omitted,
        data‑driven defaults are used (see code).

    n_hvg, hvg_method : int / str, optional
        Number of highly‑variable genes to retain for graph construction
        and the method used for HVG selection (default: dispersion).

    lowrank_k : int, optional
        Number of singular vectors kept in the truncated‑SVD low‑rank step.

    blend_alpha : float ∈ [0,1]
        Weight of the denoised matrix when blended with the *original*
        log‑transformed matrix (``1.0`` → no blending).

    beta_shrink, shrink_thresh : float
        Conditional shrinkage of very small post‑processing values
        (helps the Poisson constraint).

    scale_columns : bool
        If ``True``, rescales genes so that column sums equal those of the
        original count matrix (helps global count conservation).

    column_scale_clip : float
        Upper‑ and lower‑bounds for the gene‑wise scaling factors when
        ``scale_columns`` is active.

    verbose : bool
        Print progress messages when ``True``.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) counts, same shape as ``X``.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks, defaults, RNG
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense ``float64`` array (scprep handles sparse gracefully)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # Dynamic defaults that work well for PBMC‑scale data
    if knn is None:
        knn = max(30, int(0.05 * n_cells))
    if t is None:
        t = 4                                           # a moderate diffusion depth
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if lowrank_k is None:
        lowrank_k = max(30, int(0.02 * n_hvg))

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "lowrank_k:", lowrank_k,
              "blend_alpha:", blend_alpha)

    # --------------------------------------------------------------
    # 1️⃣  Library‑size normalisation (rows → 1)
    # --------------------------------------------------------------
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_arr,
        rescale=1.0,
        return_library_size=True,
    )   # X_norm rows sum to 1; libsize = original per‑cell library sizes
    libsize = libsize.ravel()  # shape (n_cells,)

    # --------------------------------------------------------------
    # 2️⃣  Log1p variance‑stabilising transform
    # --------------------------------------------------------------
    Y = np.log1p(X_norm)       # shape (n_cells, n_genes), all ≥0

    # --------------------------------------------------------------
    # 3️⃣  HVG selection (dispersion based by default)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(Y, n_hvg)
    else:    # fallback: pick by highest variance
        if n_hvg is None or n_hvg >= Y.shape[1]:
            hvgs = np.arange(Y.shape[1])
        else:
            variances = np.var(Y, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] selected HVGs :", hvgs.size)

    Y_graph = Y[:, hvgs]       # data used for graph construction

    # --------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (fast PCA internally)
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
    diff_op = graph.diff_op          # row‑stochastic transition matrix (sparse)

    # --------------------------------------------------------------
    # 5️⃣  Diffuse *including the original* (uniform averaging)
    # --------------------------------------------------------------
    diffused = _diffuse_weighted_average_including_self(
        Y,
        diff_op,
        n_iter=t,
    )

    # --------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation of the log‑matrix
    # --------------------------------------------------------------
    lowrank = _lowrank_approximation(
        Y,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # --------------------------------------------------------------
    # 7️⃣  Gene‑wise variance weighting when mixing diffusion & low‑rank
    # --------------------------------------------------------------
    eps = 1e-12
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)
    weight_low = var_low / (var_low + var_diff + eps)   # (genes,)
    weight_low = weight_low[None, :]                    # broadcast to (1, genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # --------------------------------------------------------------
    # 8️⃣  Optional blending with the *original* log‑matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        combined = blend_alpha * combined + (1.0 - blend_alpha) * Y

    # --------------------------------------------------------------
    # 9️⃣  Inverse log transform → back to normalised counts
    # --------------------------------------------------------------
    combined_counts = np.expm1(combined)               # rows no longer sum to 1

    # --------------------------------------------------------------
    # 🔟  Rescale each cell back to its original library size
    # --------------------------------------------------------------
    row_sums = combined_counts.sum(axis=1, keepdims=True) + eps
    scale_factors = libsize[:, None] / row_sums        # shape (n_cells, 1)
    denoised = combined_counts * scale_factors          # now rows ≈ original counts

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # --------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)                # original per‑gene totals
        den_gene_sum = denoised.sum(axis=0)
        gene_factors = raw_gene_sum / (den_gene_sum + eps)
        gene_factors = np.clip(
            gene_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * gene_factors[None, :]

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Return dense array (same shape as input)
    # --------------------------------------------------------------
    return denoised
