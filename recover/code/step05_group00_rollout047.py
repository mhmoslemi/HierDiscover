# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC benchmark – v3)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from typing import Optional, Tuple

# ----------------------------------------------------------------------
#  Helper functions (unchanged except for doc‑strings)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Seurat‑like HVG selection based on mean‑dispersion.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (typically after √‑transform).
    n_hvg : int
        Number of genes to keep.
    n_bins : int, optional (default 20)
        Number of bins for mean‑based dispersion normalisation.

    Returns
    -------
    hvgs : np.ndarray
        Column indices of the selected highly‑variable genes.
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
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # keep top n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
) -> np.ndarray:
    """
    Apply the diffusion operator `n_iter` times and return the *average*
    of the intermediate diffused states (excluding the initial matrix).

    This averaging reduces over‑smoothing compared with a single high‑power
    diffusion.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = np.zeros_like(data)

    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur

    return acc / n_iter


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """
    For values 0 < x < thresh apply the shrinkage
        x → x² / (x + β) .
    Zeros stay zero.  This drives tiny positive entries towards zero,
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


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Return a low‑rank reconstruction of X using TruncatedSVD.
    Works on dense matrices; the output has the same shape as X.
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


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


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
    lowrank_k: Optional[int] = None,
    lowrank_weight: Optional[float] = None,
    diffusion_weight: Optional[float] = None,
    # Post‑processing
    blend_alpha: Optional[float] = None,
    beta_shrink: Optional[float] = None,
    shrink_thresh: Optional[float] = None,
    scale_columns: bool = True,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 3.0 / 8.0,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style
    diffusion pipeline.

    The improvements over the previous version are:
      * Anscombe √‑transform (c = 3/8) instead of c = 0.5.
      * Exact inverse √‑transform (square * s ² – c).
      * More HVGs, smaller k‑NN, fewer diffusion steps.
      * Larger low‑rank contribution with a configurable blend.
      * Aggressive but safe shrinkage of sub‑threshold values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Control graph construction and diffusion (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used to build the graph.
        ``None`` → ``min(5000, 0.15·n_genes)``.

    hvg_method : {"disp", "var"}
        HVG selection strategy – mean‑dispersion (default) or simple variance.

    lowrank_k : int or None
        Number of SVD components for the low‑rank reconstruction.
        ``None`` → ``min(30, n_cells)``.

    lowrank_weight, diffusion_weight : float or None
        Relative contribution of low‑rank and diffusion components.
        If ``None`` they default to 0.6 and 0.4 respectively.

    blend_alpha : float in [0, 1] or None
        Weight used when blending the denoised matrix with the original
        row‑normalised matrix (helps avoid over‑smoothing).  Default 0.95.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small positive values.

    scale_columns : bool
        If ``True``, each gene is rescaled to match its original raw library‑size
        total (clipped by ``column_scale_clip``).  Improves MSE.

    column_scale_clip : float
        Maximum absolute multiplicative factor applied during column scaling.

    sqrt_const : float
        Constant added inside the square‑root variance stabilisation
        (Anscombe transform).  ``3/8`` works well for Poisson data.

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

    # Convert to a dense float64 array (scprep works with both dense & sparse)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ---- auto‑tuned defaults ------------------------------------------------
    if knn is None:
        # a small neighbourhood works well for PBMC (≈0.5% of cells)
        knn = max(5, int(0.005 * n_cells))
    if t is None:
        t = 2                     # two diffusion steps (averaged)
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(5000, int(0.15 * n_genes))
    if n_pca is None:
        # PCA is only needed for the graph, not for the final matrix
        n_pca = min(30, n_hvg)
    if lowrank_k is None:
        lowrank_k = min(30, n_cells)
    if lowrank_weight is None:
        lowrank_weight = 0.6
    if diffusion_weight is None:
        diffusion_weight = 0.4
    if blend_alpha is None:
        blend_alpha = 0.95
    if beta_shrink is None:
        beta_shrink = 0.05
    if shrink_thresh is None:
        shrink_thresh = 0.9

    # Normalise component weights so they sum to 1
    total_w = lowrank_weight + diffusion_weight
    if total_w == 0:
        lowrank_weight = diffusion_weight = 0.0
    else:
        lowrank_weight /= total_w
        diffusion_weight /= total_w

    # Optional verbosity
    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑parameters → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "lowrank_k:", lowrank_k,
              "lowrank_w:", lowrank_weight, "diff_w:", diffusion_weight)

    # ------------------------------------------------------------------
    # 1️⃣   √‑variance‑stabilising transform (Anscombe)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣   Library‑size normalisation *in the √‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    # scprep.normalize.library_size_normalize returns the normalised matrix
    # and, if requested, the per‑cell library size (here the sum of sqrt‑values)
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )   # X_norm rows sum to 1, libsize_sqrt = row sums of X_sqrt

    # ------------------------------------------------------------------
    # 3️⃣   HVG selection on the normalised √‑matrix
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
    # 4️⃣   Build the cell‑cell graph (fast PCA internally)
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
    # 5️⃣   Diffuse the *full* normalised √‑matrix
    # ------------------------------------------------------------------
    diffused = _diffuse_average(X_norm, diff_op, t) if t > 0 else X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣   Low‑rank (truncated‑SVD) approximation of the full matrix
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(X_norm, n_components=lowrank_k,
                                     random_state=random_state)

    # ------------------------------------------------------------------
    # 7️⃣   Combine diffusion and low‑rank components
    # ------------------------------------------------------------------
    combined = diffusion_weight * diffused + lowrank_weight * lowrank

    # ------------------------------------------------------------------
    # 8️⃣   Row‑normalise again (required before the inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 9️⃣   Optional blending with the *original* normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = (
            blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm
        )

    # ------------------------------------------------------------------
    # 🔟   Inverse √‑transform (exact) and restore per‑cell library scaling
    # ------------------------------------------------------------------
    # At this stage rows sum to 1 in the √‑space.
    # Re‑scale each row to the original √‑library size and square,
    # then subtract the constant used in the forward transform.
    denoised = np.square(combined_norm * libsize_sqrt[:, None]) - sqrt_const

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)          # original totals per gene
        den_gene_sum = denoised.sum(axis=0)       # totals after denoising
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors   # broadcasting over rows

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised, beta=beta_shrink, thresh=shrink_thresh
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
