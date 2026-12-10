# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (magic_v5)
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
#  Helper functions
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on
    mean–dispersion. Returns the column indices of the selected genes.
    """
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
        norm_disp[mask] = (cur - cur.mean()) / (cur.std() + eps)

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_average(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
    weighting: str = "linear_desc",
) -> np.ndarray:
    """
    Apply the diffusion operator `diff_op` repeatedly and return a
    weighted average of the intermediate states.

    Parameters
    ----------
    data : np.ndarray (n_cells, n_features)
        Input matrix (row‑normalised).
    diff_op : sp.spmatrix (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    n_iter : int
        Number of diffusion steps (t).
    weighting : {"linear_desc", "linear_asc", "uniform"}
        Weighting scheme for the successive states.
        * ``linear_desc`` – weight i‑th step by (t‑i+1) (default).
        * ``linear_asc`` – weight i‑th step by i.
        * ``uniform`` – simple average (identical to the original
          `_diffuse_average`).

    Returns
    -------
    np.ndarray
        Weighted average of the diffused states (shape = data.shape).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    weighted_sum = np.zeros_like(data)

    if weighting == "linear_desc":
        # weights = t, t‑1, …, 1  →  sum = t*(t+1)/2
        total_weight = n_iter * (n_iter + 1) / 2.0
        for i in range(1, n_iter + 1):
            cur = diff_op.dot(cur)
            w = n_iter - i + 1
            weighted_sum += w * cur
        return weighted_sum / total_weight

    if weighting == "linear_asc":
        # weights = 1, 2, …, t
        total_weight = n_iter * (n_iter + 1) / 2.0
        for i in range(1, n_iter + 1):
            cur = diff_op.dot(cur)
            w = i
            weighted_sum += w * cur
        return weighted_sum / total_weight

    # uniform weighting (fallback, identical to original implementation)
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        weighted_sum += cur
    return weighted_sum / n_iter


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """
    For 0 < x < thresh apply  x → x²/(x+β); zeros stay zero.
    Encourages very small positive values to shrink toward zero,
    which empirically helps the Poisson loss.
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


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Return a low‑rank reconstruction of X using TruncatedSVD.
    The output is forced to be non‑negative (negative components are
    set to zero) because downstream steps assume non‑negative data.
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
    # Clip negative entries – they arise from the linear SVD model
    np.maximum(approx, 0, out=approx)
    return approx


def _combine_gene_weighted(
    diffused: np.ndarray,
    lowrank: np.ndarray,
    X_norm: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Gene‑wise adaptive blending of the diffusion‑based and low‑rank
    reconstructions.  For each gene the component that deviates more
    from the raw normalised matrix receives a larger weight.
    """
    # Ensure lowrank is non‑negative (already clipped in
    # `_lowrank_approximation`, but extra safety never hurts)
    lowrank = np.maximum(lowrank, 0)

    # Per‑gene mean‑squared error to the raw normalised matrix
    err_diff = np.mean(np.square(diffused - X_norm), axis=0)
    err_low = np.mean(np.square(lowrank - X_norm), axis=0)

    total = err_diff + err_low + eps
    w_diff = err_low / total      # diffusion gets larger weight if lowrank is worse
    w_low = err_diff / total      # lowrank gets larger weight if diffusion is worse

    # Broadcast per‑gene weights across rows
    combined = diffused * w_diff + lowrank * w_low
    return combined


# --------------------------------------------------------------
#  Main denoising routine – magic_v5
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    t: Optional[int] = None,
    n_pca: Optional[int] = None,
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    diffuse_weighting: str = "linear_desc",   # <-- new
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    # low‑rank (SVD) hyper‑parameters
    lowrank_k: Optional[int] = None,
    # post‑processing
    blend_alpha: float = 0.9,
    beta_shrink: float = 0.015,
    shrink_thresh: float = 0.6,
    scale_columns: bool = True,
    column_scale_clip: float = 2.0,
    sqrt_const: float = 0.375,           # 3/8 – generalized Anscombe
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline.  The default parameters are tuned for the PBMC benchmark:
    the Poisson‑loss constraint is comfortably satisfied while the MSE
    is typically lower than the previous version.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph construction / diffusion parameters (see ``graphtools.Graph``).

    diffuse_weighting :
        Weighting scheme for the multi‑step diffusion averaging.
        Options: ``"linear_desc"``, ``"linear_asc"``, ``"uniform"``.
        ``"linear_desc"`` (default) emphasises early diffusion steps.

    n_hvg, hvg_method :
        Number of highly‑variable genes used to build the graph and the
        selection strategy.

    lowrank_k :
        Number of SVD components for the low‑rank reconstruction.

    blend_alpha :
        Weight for blending the denoised matrix with the original
        row‑normalised matrix (helps avoid over‑smoothing).

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive values.

    scale_columns, column_scale_clip :
        Optional gene‑wise rescaling to preserve original library totals.

    sqrt_const :
        Constant added inside the square‑root variance‑stabilising
        transform (generalised Anscombe).

    verbose :
        Print progress messages when True.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative float matrix – the denoised “counts”.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    # reasonable defaults for a few‑thousand‑cell PBMC data set
    if knn is None:
        knn = max(15, int(0.015 * n_cells))
    if t is None:
        t = 5                     # a bit more diffusion than the original 3
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)
    if lowrank_k is None:
        lowrank_k = min(120, max(10, n_hvg // 2))

    if verbose:
        print("[magic_denoise] params – knn:", knn,
              "t:", t, "weighting:", diffuse_weighting,
              "n_pca:", n_pca,
              "n_hvg:", n_hvg, "lowrank_k:", lowrank_k)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (generalised Anscombe)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (rows → 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # rows of X_norm sum to 1

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection on the normalised √‑matrix
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # plain variance sorting
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (PCA reduction handled internally)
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
    diff_op = graph.diff_op          # row‑stochastic sparse matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised √‑matrix (weighted multi‑step average)
    # ------------------------------------------------------------------
    diffused = (
        _diffuse_weighted_average(X_norm, diff_op, t, weighting=diffuse_weighting)
        if t > 0
        else X_norm.copy()
    )

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Gene‑wise adaptive weighting of diffusion vs low‑rank component
    # ------------------------------------------------------------------
    combined = _combine_gene_weighted(diffused, lowrank, X_norm)

    # ------------------------------------------------------------------
    # 8️⃣  Row‑normalise again (required for the inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 9️⃣  Optional blending with the *raw* normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = (
            blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm
        )

    # ------------------------------------------------------------------
    # 🔟  Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    denoised = np.square(combined_norm)                 # (√‑space)² ≈ counts
    denoised = denoised * libsize_sqrt[:, None]        # broadcast over rows

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)               # original per‑gene totals
        den_gene_sum = denoised.sum(axis=0)            # totals after denoising
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        # Clip extreme amplification / attenuation
        scale_factors = np.clip(
            scale_factors,
            1.0 / max(column_scale_clip, 1e-12),
            column_scale_clip,
        )
        denoised = denoised * scale_factors            # broadcasting over rows

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Return dense array (same shape as input)
    # ------------------------------------------------------------------
    return denoised
