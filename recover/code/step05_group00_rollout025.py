# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC benchmark – v3)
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
#  Helper functions (top‑level – no closures)
# --------------------------------------------------------------

def _select_hvg_dispersion(X_norm: np.ndarray,
                           n_hvg: int,
                           n_bins: int = 20) -> np.ndarray:
    """
    Seurat‑like HVG selection based on mean‑dispersion.
    Returns column indices of the selected genes.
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


def _diffuse_average(data: np.ndarray,
                     diff_op: sp.spmatrix,
                     n_iter: int) -> np.ndarray:
    """
    Apply the diffusion operator `n_iter` times and return the *average*
    of the intermediate states (excluding the initial matrix).  This
    reduces over‑smoothing compared with a single high‑power diffusion.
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
    For 0 < x < thresh apply x → x²/(x+β); zeros stay zero.
    Encourages very small values to shrink toward zero (helps Poisson loss).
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


def _lowrank_approximation_dynamic(X: np.ndarray,
                                   variance_thresh: float = 0.85,
                                   max_components: Optional[int] = None,
                                   random_state: Optional[int] = None) -> Tuple[np.ndarray, float]:
    """
    Return a low‑rank reconstruction of X using TruncatedSVD.
    The number of components is chosen automatically so that the
    cumulative explained variance exceeds `variance_thresh`.
    Returns the reconstruction and the fraction of variance explained
    by the low‑rank part (used for weighting later).
    """
    n_cells, n_genes = X.shape
    max_possible = min(n_cells, n_genes) - 1
    if max_components is None:
        max_components = min(100, max_possible)
    else:
        max_components = min(max_components, max_possible)

    # First run with the maximal number of components to inspect variance
    svd_full = TruncatedSVD(
        n_components=max_components,
        random_state=random_state,
        algorithm='randomized',
        n_iter=5,
    )
    low_full = svd_full.fit_transform(X)
    explained = np.cumsum(svd_full.explained_variance_ratio_)
    # Find the smallest k that reaches the variance threshold
    k = np.searchsorted(explained, variance_thresh) + 1
    k = max(1, min(k, max_components))

    # Re‑fit with the selected k (cheaper)
    svd = TruncatedSVD(
        n_components=k,
        random_state=random_state,
        algorithm='randomized',
        n_iter=5,
    )
    low = svd.fit_transform(X)
    approx = svd.inverse_transform(low)

    # Fraction of variance captured by the low‑rank part
    var_frac = float(np.sum(svd.explained_variance_ratio_))

    # Ensure non‑negative entries (truncated SVD can produce slight negatives)
    np.maximum(approx, 0, out=approx)
    return approx, var_frac


# --------------------------------------------------------------
#  Main denoising routine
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
    # low‑rank (SVD) hyper‑parameters
    lowrank_variance_thresh: float = 0.85,
    lowrank_max_components: Optional[int] = None,
    # post‑processing
    blend_alpha: float = 0.95,
    beta_shrink: float = 0.03,
    shrink_thresh: float = 0.8,
    scale_columns: bool = True,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.5,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline with a variance‑aware low‑rank component and a
    mathematically correct inverse square‑root transform.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Control graph construction and diffusion (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        HVG selection strategy – mean‑dispersion (default) or variance ranking.

    lowrank_variance_thresh : float (0–1)
        Target cumulative explained variance for the low‑rank SVD part
        (default 0.85).

    lowrank_max_components : int or None
        Upper bound on SVD components; ``None`` → 100 or the maximum allowed.

    blend_alpha : float ∈ [0, 1]
        Weight for blending the denoised matrix with the original
        normalised matrix (helps avoid over‑smoothing).

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of very small positive values.

    scale_columns : bool
        If True, rescale each gene to preserve its original total count
        (clipped by ``column_scale_clip``).

    column_scale_clip : float
        Maximum absolute multiplicative factor applied during column scaling.

    sqrt_const : float
        Constant added inside the square‑root variance‑stabilising transform.
        ``0.5`` corresponds to the classic Anscombe‑like transform.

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

    # reasonable defaults if not supplied
    if knn is None:
        knn = max(10, int(0.01 * n_cells))
    if n_pca is None:
        n_pca = min(100, int(0.5 * n_hvg) if n_hvg else 50)
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    # dynamic diffusion steps: more cells → a few more steps
    if t is None:
        t = max(2, min(5, int(np.log2(n_cells / 500) + 3)))
    # sanity checks
    blend_alpha = float(np.clip(blend_alpha, 0.0, 1.0))
    beta_shrink = max(0.0, beta_shrink)
    shrink_thresh = max(0.0, shrink_thresh)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "sqrt_const:", sqrt_const)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    # `scprep.normalize.library_size_normalize` returns the row‑scaled matrix
    # and the original per‑cell library size (here the sum of √ values).
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )   # X_norm rows sum to 1, libsize_sqrt = row sums of X_sqrt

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
    # 5️⃣  Diffuse the *full* normalised √‑matrix
    # ------------------------------------------------------------------
    if t > 0:
        diffused = _diffuse_average(X_norm, diff_op, t)
    else:
        diffused = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # ------------------------------------------------------------------
    lowrank, lowrank_var_frac = _lowrank_approximation_dynamic(
        X_norm,
        variance_thresh=lowrank_variance_thresh,
        max_components=lowrank_max_components,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Combine diffusion and low‑rank components
    # ------------------------------------------------------------------
    # Use the variance fraction captured by the low‑rank part as its weight.
    # This automatically balances the two signals.
    lowrank_weight = lowrank_var_frac
    diffusion_weight = 1.0 - lowrank_weight
    # Guard against pathological extremes
    lowrank_weight = np.clip(lowrank_weight, 0.1, 0.9)
    diffusion_weight = 1.0 - lowrank_weight

    if verbose:
        print("[magic_denoise] low‑rank variance fraction:", lowrank_var_frac)
        print("[magic_denoise] weighting → lowrank:", lowrank_weight,
              "diffusion:", diffusion_weight)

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
    # At this point we are still in sqrt‑space (rows sum to 1).
    # Recover sqrt(count + const) per cell, then invert the transform.
    sqrt_est = combined_norm * libsize_sqrt[:, None]               # ≈ sqrt(count+const)
    denoised = np.square(sqrt_est) - sqrt_const                   # invert √
    np.maximum(denoised, 0, out=denoised)                         # non‑negative

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)          # original totals per gene
        den_gene_sum = denoised.sum(axis=0)       # totals after denoising
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        scale_factors = np.clip(scale_factors,
                                1.0 / column_scale_clip,
                                column_scale_clip)
        denoised = denoised * scale_factors   # broadcasting over rows

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Numerical safety – enforce non‑negativity (again)
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Return dense array (same shape as input)
    # ------------------------------------------------------------------
    return denoised
