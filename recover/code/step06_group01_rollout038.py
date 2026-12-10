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


# --------------------------------------------------------------
#  Helper functions
# --------------------------------------------------------------

def _select_hvg_dispersion(X_norm: np.ndarray,
                           n_hvg: int,
                           n_bins: int = 20) -> np.ndarray:
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion.
    Returns column indices of the selected genes.
    Parameters
    ----------
    X_norm : np.ndarray
        Row‑normalised matrix (rows sum to 1) on which to compute HVGs.
    n_hvg : int
        Number of HVGs to keep. If ``None`` or out of range, all genes are kept.
    n_bins : int, default 20
        Number of bins for the mean‑dispersion trend.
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

    # Z‑score within each bin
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


def _diffuse_weighted_average(data: np.ndarray,
                              diff_op: sp.spmatrix,
                              n_iter: int,
                              weight: str = "linear") -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` ``n_iter`` times and return a
    weighted average of all intermediate states.  Early steps receive a lower
    weight; later steps receive a higher weight.  Supported weighting schemes:
    ``"linear"``  – weight = step index (1,2,…,n_iter)  
    ``"quadratic"`` – weight = (step index)²  
    any other value – uniform weighting (equivalent to ``_diffuse_average``).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = np.zeros_like(data)
    total_weight = 0.0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)          # one diffusion step
        if weight == "linear":
            w = float(i)
        elif weight == "quadratic":
            w = float(i * i)
        else:
            w = 1.0
        acc += w * cur
        total_weight += w

    return acc / total_weight


def _shrink_small_values_conditional(X: np.ndarray,
                                     beta: float,
                                     thresh: float = 1.0) -> np.ndarray:
    """
    For 0 < x < ``thresh`` apply   x → x²/(x+β);   zeros stay zero.
    This non‑linear shrinkage pushes very small positive values toward zero,
    which is beneficial for the Poisson loss.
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


# --------------------------------------------------------------
#  Main denoising routine – v4
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # Graph‑diffusion hyper‑parameters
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
    # Low‑rank (SVD) hyper‑parameters
    lowrank_k: int = 80,
    lowrank_weight: float = 0.3,
    diffusion_weight: float = 0.7,
    # Post‑processing
    blend_alpha: float = 0.9,
    beta_shrink: float = 0.03,
    shrink_thresh: float = 0.5,
    scale_columns: bool = True,
    column_scale_clip: float = 3.0,
    sqrt_const: float = 0.5,
    diffusion_weighting: str = "linear",
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline.  The defaults are tuned for the PBMC benchmark:
    stronger smoothing (larger ``t`` and ``knn``), a weighted‑average diffusion
    that favours later steps, and a higher blend toward the smoothed matrix.
    The routine respects the Poisson‑loss hard constraint while aiming to
    lower the MSE on log‑normalised data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph construction / diffusion parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used to build the graph.
        ``None`` → ``min(4000, 0.25·n_genes)``.

    hvg_method : {"disp", "var"}
        HVG selection strategy – mean‑dispersion (default) or plain variance.

    lowrank_k : int
        Number of SVD components for the low‑rank reconstruction.

    lowrank_weight, diffusion_weight : float
        Relative contribution of low‑rank and diffusion components.
        They are normalised internally so that the sum equals 1.

    blend_alpha : float ∈ [0, 1]
        Weight used when blending the denoised matrix with the original
        (row‑normalised) matrix – higher values give a stronger smoothing effect.
        ``1.0`` → pure smoothed matrix, ``0`` → raw normalised matrix.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small positive values.

    scale_columns : bool
        If True, each gene is rescaled to match its original raw library‑size
        total (clipped by ``column_scale_clip``).  This step reduces systematic
        gene‑wise bias introduced by diffusion.

    column_scale_clip : float
        Maximum absolute multiplicative factor applied during column scaling.
        A tighter clip (default 3.0) prevents extreme amplification of noisy genes.

    sqrt_const : float
        Constant added inside the square‑root variance‑stabilising transform.
        ``0.5`` works well for typical UMI data.

    diffusion_weighting : {"linear", "quadratic", "uniform"}
        Weighting scheme for the diffusion averaging.  ``"linear"`` gives later
        diffusion steps more influence.

    verbose : bool
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative float matrix – the denoised “counts”.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks, defaults, RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    # sensible defaults for typical PBMC data
    if knn is None:
        knn = max(15, int(0.015 * n_cells))
    if t is None:
        t = 5
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in the √‑space (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True
    )   # rows of X_norm sum to 1, libsize_sqrt = per‑cell √‑library sizes

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection on the normalised √‑matrix
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (fast PCA internally)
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised √‑matrix with weighted averaging
    # ------------------------------------------------------------------
    diffused = _diffuse_weighted_average(
        X_norm,
        diff_op,
        n_iter=t,
        weight=diffusion_weighting,
    ) if t > 0 else X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Combine diffusion and low‑rank components (weights normalised)
    # ------------------------------------------------------------------
    tot_w = lowrank_weight + diffusion_weight
    if tot_w == 0:
        lowrank_weight = diffusion_weight = 0.0
    else:
        lowrank_weight /= tot_w
        diffusion_weight /= tot_w
    combined = diffusion_weight * diffused + lowrank_weight * lowrank

    # ------------------------------------------------------------------
    # 8️⃣  Row‑normalise again (required for the inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 9️⃣  Optional blending with the *raw* normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    # At this point we are still in the √‑space (rows sum to 1).
    denoised = np.square(combined_norm)                     # (√‑space)² ≈ counts
    denoised = denoised * libsize_sqrt[:, None]            # broadcast to rows

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)                    # original totals per gene
        den_gene_sum = denoised.sum(axis=0)                 # totals after denoising
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        # Clip extreme amplification / attenuation
        scale_factors = np.clip(
            scale_factors,
            1.0 / max(column_scale_clip, 1e-12),
            column_scale_clip,
        )
        denoised = denoised * scale_factors   # broadcasting over rows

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
