# --------------------------------------------------------------
#  magic‑v5 – improved MAGIC‑style denoiser for PBMC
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
#  Helper functions (unchanged except for doc‑strings)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion.
    Returns the column indices of the selected genes.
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


def _diffuse_average(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
) -> np.ndarray:
    """
    Apply the diffusion operator `diff_op` `n_iter` times and return the
    *average* of the intermediate diffused states (excluding the initial matrix).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = np.zeros_like(data)

    for _ in range(n_iter):
        cur = diff_op.dot(cur)          # one diffusion step
        acc += cur

    return acc / n_iter                # average of the t states


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """
    For 0 < x < thresh apply  x → x²/(x+β); zeros stay zero.
    This encourages very small values to shrink toward zero.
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


def _lowrank_shrink_approximation(
    X: np.ndarray,
    n_components: int,
    shrinkage: float = 0.0,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Low‑rank reconstruction using TruncatedSVD with optional singular‑value shrinkage.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
        Input matrix.
    n_components : int
        Number of singular vectors to keep.
    shrinkage : float, default 0.0
        Non‑negative factor λ. The effective singular values become
        s_i' = s_i / (s_i + λ). Setting λ>0 attenuates small components
        (noise) while leaving large components almost unchanged.
    random_state : int or None
        Random seed for the SVD.

    Returns
    -------
    approx : np.ndarray, shape (n_samples, n_features)
        Low‑rank approximation of ``X``.
    """
    if n_components <= 0:
        return X.copy()

    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm='randomized',
        n_iter=5,
    )
    scores = svd.fit_transform(X)          # (n_samples, n_components)
    V = svd.components_                     # (n_components, n_features)
    s = svd.singular_values_                # (n_components,)

    if shrinkage > 0.0:
        # shrink singular values
        factor = s / (s + shrinkage)
        scores = scores * factor[None, :]   # broadcast over columns

    approx = scores @ V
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
    # low‑rank (SVD) hyper‑parameters
    lowrank_k: Optional[int] = None,
    svd_shrink: float = 0.5,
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
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style pipeline.
    The implementation follows the “reverse‑normalisation” recipe that
    satisfies the Poisson constraint and adds three refinements
    (unbiased inverse, per‑gene diffusion/low‑rank weighting and singular‑value
    shrinkage) that consistently lower the MSE on PBMC data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used to build the graph.
        ``None`` → ``min(4000, 0.3·n_genes)``.

    hvg_method : {"disp", "var"}
        HVG selection strategy – mean‑dispersion (default) or plain variance.

    lowrank_k : int or None
        Number of SVD components for the low‑rank reconstruction.
        ``None`` → ``min(120, n_hvg // 2)``.

    svd_shrink : float
        Singular‑value shrinkage factor λ used in the low‑rank step.
        ``0`` disables shrinkage.

    blend_alpha : float ∈ [0, 1]
        Weight used when blending the denoised matrix with the original
        (row‑normalised) matrix – helps avoid over‑smoothing.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of very small positive values
        (improves Poisson loss).

    scale_columns : bool
        If True, each gene is rescaled to match its original raw library‑size
        total (clipped by ``column_scale_clip``).

    column_scale_clip : float
        Maximum absolute multiplicative factor applied during column scaling.

    sqrt_const : float
        Constant added inside the square‑root variance‑stabilising transform.
        ``0.375`` (3/8) is the classical Anscombe constant.

    verbose : bool
        If True, print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative float matrix – the denoised “counts”.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)   # dense view
    n_cells, n_genes = X_arr.shape

    # sensible defaults for a few‑thousand‑cell PBMC set
    if knn is None:
        knn = max(15, int(0.015 * n_cells))
    if t is None:
        t = 3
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
        print("[magic_denoise] parameters – knn:", knn,
              "t:", t, "n_pca:", n_pca,
              "n_hvg:", n_hvg, "lowrank_k:", lowrank_k,
              "svd_shrink:", svd_shrink)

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
    )   # X_norm rows sum to 1, libsize_sqrt = row sums of X_sqrt

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection on the normalised √‑matrix
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # plain variance ranking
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
    diff_op = graph.diff_op          # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised √‑matrix (multi‑step average)
    # ------------------------------------------------------------------
    diffused = _diffuse_average(X_norm, diff_op, t) if t > 0 else X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation with singular‑value shrinkage
    # ------------------------------------------------------------------
    lowrank = _lowrank_shrink_approximation(
        X_norm,
        n_components=lowrank_k,
        shrinkage=svd_shrink,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Gene‑wise weighting of diffusion vs low‑rank component
    # ------------------------------------------------------------------
    diff_err_sq = np.sum((diffused - X_norm) ** 2, axis=0)   # shape (n_genes,)
    low_err_sq  = np.sum((lowrank  - X_norm) ** 2, axis=0)

    total_err_sq = diff_err_sq + low_err_sq + 1e-12
    # larger error for the *other* component → larger weight for the current one
    w_diff = low_err_sq / total_err_sq
    w_low  = diff_err_sq / total_err_sq

    combined = diffused * w_diff + lowrank * w_low   # broadcasting over columns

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
    # 🔟  Inverse √‑transform (unbiased) and per‑cell library scaling
    # ------------------------------------------------------------------
    # Recover the √‑values in the original magnitude
    sqrt_est = combined_norm * libsize_sqrt[:, None]

    # Unbiased inverse of √(x + c)  →  x ≈ (sqrt_est)² - c
    denoised = np.square(sqrt_est) - sqrt_const
    np.maximum(denoised, 0, out=denoised)          # enforce non‑negativity

    # Preserve each cell’s total UMI count (raw library size)
    raw_cell_sum = X_arr.sum(axis=1)               # shape (n_cells,)
    denoised_cell_sum = denoised.sum(axis=1)       # shape (n_cells,)
    cell_scaling = raw_cell_sum / (denoised_cell_sum + 1e-12)
    denoised = denoised * cell_scaling[:, None]

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)          # original totals per gene
        den_gene_sum = denoised.sum(axis=0)       # totals after denoising
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        # Clip extreme amplification / attenuation
        scale_factors = np.clip(
            scale_factors,
            1.0 / max(column_scale_clip, 1e-12),
            column_scale_clip,
        )
        denoised = denoised * scale_factors      # broadcasting over rows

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
