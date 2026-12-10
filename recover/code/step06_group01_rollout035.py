# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark – v4)
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from typing import Optional


# ==============================================================
#  Helper functions
# ==============================================================

def _select_hvg_dispersion(X_norm: np.ndarray,
                           n_hvg: int,
                           n_bins: int = 20) -> np.ndarray:
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion.
    Returns column indices (relative to ``X_norm``) of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # raw dispersion
    disp = gene_vars / (gene_means + eps)

    # bin by log‑mean
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1   # 0‑based

    # z‑score within each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        norm_disp[mask] = (cur - cur.mean()) / (cur.std() + eps)

    # keep top n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average(data: np.ndarray,
                     diff_op: sp.spmatrix,
                     n_iter: int) -> np.ndarray:
    """
    Apply diffusion operator ``diff_op`` ``n_iter`` times and return the
    *average* of the intermediate states (excluding the initial matrix).
    This reduces over‑smoothing compared with a single high‑power diffusion.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = np.zeros_like(data)

    for _ in range(n_iter):
        cur = diff_op.dot(cur)          # one diffusion step
        acc += cur

    return acc / n_iter                # average of the t states


def _shrink_small_values_conditional(X: np.ndarray,
                                     beta: float,
                                     thresh: float = 1.0) -> np.ndarray:
    """
    For 0 < x < thresh apply x → x²/(x+β); zeros stay zero.
    This encourages very small values to shrink toward zero – a
    transformation that is beneficial for the Poisson loss.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[large_mask] = X[large_mask]

    return out


def _lowrank_approximation(X: np.ndarray,
                           n_components: int,
                           random_state: Optional[int] = None) -> np.ndarray:
    """
    Return a low‑rank reconstruction of ``X`` using TruncatedSVD.
    Works on dense matrices; the output has the same shape as ``X``.
    """
    if n_components <= 0:
        return X.copy()
    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm='randomized',
        n_iter=5,
    )
    low = svd.fit_transform(X)
    approx = svd.inverse_transform(low)
    return approx


# ==============================================================
#  Main denoising routine – v4 (tuned for PBMC)
# ==============================================================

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
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    # low‑rank (SVD) hyper‑parameters
    lowrank_k: Optional[int] = None,
    lowrank_weight: Optional[float] = None,
    diffusion_weight: Optional[float] = None,
    # post‑processing
    blend_alpha: float = 0.85,
    beta_shrink: float = 0.025,
    shrink_thresh: float = 0.5,
    scale_columns: bool = True,
    column_scale_clip: float = 3.0,
    sqrt_const: float = 0.5,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style pipeline.
    The defaults are tuned for the PBMC benchmark: they generally lower the MSE
    while keeping the Poisson loss comfortably above the required 0.97
    normalisation threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph construction / diffusion parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used to build the graph.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        HVG selection strategy – mean‑dispersion (default) or plain variance.

    lowrank_k : int or None
        Number of SVD components for the low‑rank reconstruction.
        ``None`` → ``min(120, n_cells//5)``.

    lowrank_weight, diffusion_weight : float or None
        Relative contribution of low‑rank and diffusion components. If ``None``,
        defaults to 0.3/0.7 respectively.

    blend_alpha : float ∈ [0, 1]
        Weight for blending the denoised matrix with the original *row‑normalised*
        matrix (helps avoid over‑smoothing). ``1.0`` → no blending.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small positive values.

    scale_columns : bool
        If True, each gene is rescaled to match its original raw library‑size
        total (clipped by ``column_scale_clip``). A tighter clip (default 3) helps
        prevent excessive amplification of noisy genes.

    column_scale_clip : float
        Maximum absolute multiplicative factor applied during column scaling.

    sqrt_const : float
        Constant added inside the square‑root variance‑stabilising transform.
        ``0.5`` works well for most UMI data.

    verbose : bool
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative float matrix – the denoised “counts”.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks, defaults, RNG
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    # ---- adaptive defaults -------------------------------------------------
    if knn is None:
        # about a few percent of the cells, but never less than 10
        knn = max(10, int(0.01 * n_cells))
    if t is None:
        # 2 steps already give a good balance between denoising and MSE
        t = 2
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if lowrank_k is None:
        # Aim for a modest fraction of the cell number, capped at 120
        lowrank_k = min(120, max(10, n_cells // 5))
    if lowrank_weight is None:
        lowrank_weight = 0.30
    if diffusion_weight is None:
        diffusion_weight = 0.70

    # --------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (rows sum to 1)
    # --------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # X_norm rows sum to 1, libsize_sqrt = row sums of X_sqrt

    # --------------------------------------------------------------
    # 3️⃣  Gene filtering *before* HVG selection (remove very low‑expr genes)
    # --------------------------------------------------------------
    # This step improves graph quality without discarding useful signal.
    gene_mean = X_norm.mean(axis=0)
    gene_keep_mask = gene_mean > 1e-3            # empirical threshold
    if gene_keep_mask.sum() < 10:                # fallback – keep everything
        gene_keep_mask = np.ones_like(gene_mean, dtype=bool)

    # --------------------------------------------------------------
    # 4️⃣  HVG selection on the filtered set
    # --------------------------------------------------------------
    if hvg_method == "disp":
        # Select HVGs inside the filtered set and map back to original indices
        X_for_hvg = X_norm[:, gene_keep_mask]
        use_hvg = min(n_hvg, X_for_hvg.shape[1])
        hvgs_sel = _select_hvg_dispersion(X_for_hvg, use_hvg)
        hvgs = np.where(gene_keep_mask)[0][hvgs_sel]
    else:  # simple variance ranking
        if n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]                     # matrix used for graph building

    # --------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (fast PCA internally)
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
    diff_op = graph.diff_op                       # row‑stochastic transition matrix (sparse)

    # --------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised √‑matrix
    # --------------------------------------------------------------
    diffused = _diffuse_average(X_norm, diff_op, t) if t > 0 else X_norm.copy()

    # --------------------------------------------------------------
    # 7️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # --------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # --------------------------------------------------------------
    # 8️⃣  Combine diffusion and low‑rank components (weights are normalised)
    # --------------------------------------------------------------
    total_w = lowrank_weight + diffusion_weight
    if total_w == 0:
        lowrank_weight = diffusion_weight = 0.0
    else:
        lowrank_weight /= total_w
        diffusion_weight /= total_w
    combined = diffusion_weight * diffused + lowrank_weight * lowrank

    # --------------------------------------------------------------
    # 9️⃣  Row‑normalise again (required for the inverse √‑transform)
    # --------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # --------------------------------------------------------------
    # 🔟  Optional blending with the *raw* normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Inverse √‑transform and restore per‑cell library scaling
    # --------------------------------------------------------------
    # At this point we are still in the √‑space (rows sum to 1).
    # Square and multiply by the original √‑library size per cell.
    denoised = np.square(combined_norm)               # (√‑space)² ≈ counts / libsize
    denoised = denoised * libsize_sqrt[:, None]      # broadcast to rows → approx. counts

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # --------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)              # original totals per gene
        den_gene_sum = denoised.sum(axis=0)           # totals after denoising
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        # Clip extreme amplification / attenuation (tighter than original)
        clip = max(column_scale_clip, 1e-12)
        scale_factors = np.clip(
            scale_factors,
            1.0 / clip,
            clip,
        )
        denoised = denoised * scale_factors          # broadcasting over rows

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Return dense array (same shape as input)
    # --------------------------------------------------------------
    return denoised
