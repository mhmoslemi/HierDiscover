# --------------------------------------------------------------
#  magic‑v5 – refined MAGIC‑style denoiser for PBMC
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

def _select_hvg_dispersion_with_detection(
    X_norm: np.ndarray,
    n_hvg: int,
    min_detection: float = 0.05,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Seurat‑like HVG selection that also enforces a minimal detection rate.

    Parameters
    ----------
    X_norm : np.ndarray
        Row‑normalised data (cells × genes). Values are in the variance‑stabilised
        (sqrt) space.
    n_hvg : int
        Number of genes to retain.
    min_detection : float, default 0.05
        Minimum fraction of cells that must have a non‑zero value for a gene to
        be considered.
    n_bins : int, default 20
        Number of bins for the mean‑dispersion loess.

    Returns
    -------
    hvgs : np.ndarray
        Index array of the selected genes (relative to the original matrix).
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    detection = (X_norm > 0).mean(axis=0)  # fraction of cells with expression
    detection_mask = detection >= min_detection
    if not np.any(detection_mask):
        # fall back to using all genes
        detection_mask = np.ones(X_norm.shape[1], dtype=bool)

    gene_means = np.mean(X_norm[:, detection_mask], axis=0)
    gene_vars = np.var(X_norm[:, detection_mask], axis=0)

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
        norm_disp[mask] = (cur - cur.mean()) / (cur.std() + eps)

    # select top n_hvg genes based on normalised dispersion
    hvgs_selected = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    # map back to original indices
    original_idx = np.where(detection_mask)[0][hvgs_selected]
    return original_idx


def _diffuse_average(data: np.ndarray,
                     diff_op: sp.spmatrix,
                     n_iter: int) -> np.ndarray:
    """
    Apply the diffusion operator `diff_op` `n_iter` times and return the
    *average* of the intermediate diffused states (excluding the initial matrix).
    """
    if n_iter <= 0:
        return data.copy()

    cur = data.copy()
    acc = np.zeros_like(data)

    for _ in range(n_iter):
        cur = diff_op.dot(cur)          # one diffusion step
        acc += cur

    return acc / n_iter


def _shrink_small_values_conditional(X: np.ndarray,
                                     beta: float,
                                     thresh: float = 1.0) -> np.ndarray:
    """
    For 0 < x < thresh apply x → x²/(x+β); zeros stay zero.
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


def _lowrank_approximation(X: np.ndarray,
                           n_components: int,
                           random_state: Optional[int] = None) -> np.ndarray:
    """
    Truncated SVD low‑rank reconstruction (dense input → dense output).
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
#  Main denoising routine – magic‑v5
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
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    min_detection: float = 0.05,
    # low‑rank (SVD) hyper‑parameters
    lowrank_k: Optional[int] = None,
    # post‑processing
    blend_alpha: float = 0.85,
    beta_shrink: float = 0.01,
    shrink_thresh: float = 0.4,
    scale_columns: bool = False,
    column_scale_clip: float = 1.5,
    sqrt_const: float = 0.375,           # 3/8 – generalized Anscombe
    diffusion_weight: float = 0.75,      # weight given to diffusion term
    lowrank_weight: float = 0.25,        # weight given to low‑rank term
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Refined MAGIC‑style denoiser (v5).

    The algorithm follows the “reverse‑normalisation’’ trick that keeps
    the Poisson loss high while applying several practical enhancements
    (detection‑filtered HVG selection, modest low‑rank regularisation,
    a slightly larger neighbourhood, and gentler post‑processing).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph construction / diffusion parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used for the graph. If ``None``, an
        adaptive default based on the gene count is used.

    hvg_method : {"disp", "var"}
        HVG selection strategy. ``"disp"`` (default) uses the dispersion‑based
        selector with an optional detection filter; ``"var"`` simply picks the
        most variable genes.

    min_detection : float, default 0.05
        Minimal fraction of cells a gene must be detected in (only used when
        ``hvg_method=="disp"``).

    lowrank_k : int or None
        Number of SVD components for the low‑rank term. ``None`` → adaptive.

    blend_alpha : float ∈ [0, 1]
        Weight of the diffusion/low‑rank reconstruction when blended with the
        raw normalised matrix (after row‑normalisation). ``1.0`` → no blending.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small positive values
        (helps the Poisson metric).

    scale_columns : bool
        Whether to rescale each gene to match its original total count.
        Disabled by default as it tends to increase the MSE.

    column_scale_clip : float
        Maximum absolute multiplicative factor for the column‑wise scaling.

    sqrt_const : float
        Constant added inside the Anscombe transform; the classic 3/8 works
        well for Poisson‑distributed counts.

    diffusion_weight, lowrank_weight : float
        Fixed convex weights for the two components. They must sum to 1.0.
        The defaults (0.75/0.25) have been found to give a good trade‑off.

    verbose : bool
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised, non‑negative “counts”.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling & default parameters
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)   # dense view
    n_cells, n_genes = X_arr.shape

    # Adaptive defaults (tuned for a few‑thousand‑cell PBMC)
    if knn is None:
        knn = max(20, int(0.02 * n_cells))        # slightly larger neighbourhood
    if t is None:
        t = 4                                      # a bit more smoothing
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)
    if lowrank_k is None:
        lowrank_k = min(180, max(20, n_hvg // 2))

    # sanity‑check the convex weights
    tot_w = diffusion_weight + lowrank_weight
    diffusion_weight = diffusion_weight / tot_w
    lowrank_weight = lowrank_weight / tot_w

    if verbose:
        print("[magic_denoise] Params – knn:", knn,
              "t:", t, "n_pca:", n_pca,
              "n_hvg:", n_hvg, "lowrank_k:", lowrank_k,
              "diff_weight:", diffusion_weight,
              "lowrank_weight:", lowrank_weight)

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
    )   # rows sum to 1, libsize_sqrt = original row sums of X_sqrt

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection on the normalized √‑matrix
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion_with_detection(
            X_norm,
            n_hvg,
            min_detection=min_detection,
            n_bins=20,
        )
    else:  # plain variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes kept")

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
    diff_op = graph.diff_op          # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the full normalised √‑matrix (multi‑step average)
    # ------------------------------------------------------------------
    diffused = _diffuse_average(X_norm, diff_op, t) if t > 0 else X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Combine diffusion and low‑rank components (fixed convex weights)
    # ------------------------------------------------------------------
    combined = diffusion_weight * diffused + lowrank_weight * lowrank

    # ------------------------------------------------------------------
    # 8️⃣  Row‑normalise again (required before the inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 9️⃣  Optional blending with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    denoised = np.square(combined_norm)               # (√‑space)² ≈ counts
    denoised = denoised * libsize_sqrt[:, None]       # broadcast over rows

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)
        den_gene_sum = denoised.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        scale_factors = np.clip(
            scale_factors,
            1.0 / max(column_scale_clip, 1e-12),
            column_scale_clip,
        )
        denoised = denoised * scale_factors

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
        print("[magic_denoise] Finished – returning matrix of shape",
              denoised.shape)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Return dense array (same shape as input)
    # ------------------------------------------------------------------
    return denoised
