# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (magic‑v5)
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
        norm_disp[mask] = (cur - cur.mean()) / (cur.std() + eps)

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average(data: np.ndarray,
                     diff_op: sp.spmatrix,
                     n_iter: int) -> np.ndarray:
    """Apply `diff_op` n_iter times and return the average of the
    intermediate states (excluding the initial matrix)."""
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
    """For 0 < x < thresh apply x → x²/(x+β); zeros stay zero."""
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
    """Return a low‑rank reconstruction of X using TruncatedSVD."""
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


def _genewise_combine(diffused: np.ndarray,
                      lowrank: np.ndarray,
                      X_norm: np.ndarray,
                      eps: float = 1e-12) -> np.ndarray:
    """
    Compute per‑gene weights for the diffusion and low‑rank components.
    The component that deviates more from the raw normalised matrix gets
    a larger weight (same philosophy as the original global weighting,
    but applied gene‑wise).
    """
    # L2 error of each component to the raw normalised matrix (per gene)
    err_diff = np.linalg.norm(diffused - X_norm, axis=0)   # shape (genes,)
    err_low  = np.linalg.norm(lowrank - X_norm, axis=0)

    total_err = err_diff + err_low + eps
    w_diff = err_low / total_err      # weight for diffusion
    w_low  = err_diff / total_err     # weight for low‑rank

    # Broadcast to (cells, genes) and combine
    combined = diffused * w_diff[None, :] + lowrank * w_low[None, :]
    return combined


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
    # post‑processing
    blend_alpha: float = 0.9,
    beta_shrink: float = 0.015,
    shrink_thresh: float = 0.6,
    scale_columns: bool = True,
    column_scale_clip: float = 2.5,
    sqrt_const: float = 0.375,           # 3/8 – generalized Anscombe
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style
    diffusion pipeline with gene‑wise weighting and a correct inverse
    variance‑stabilising transform.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)   # dense view
    n_cells, n_genes = X_arr.shape

    # Reasonable defaults for a typical PBMC dataset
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
        lowrank_k = min(150, max(10, n_hvg // 2))

    if verbose:
        print("[magic_denoise] params – knn:", knn,
              "t:", t, "n_pca:", n_pca,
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
    )   # rows of X_norm sum to 1, libsize_sqrt = row sums of X_sqrt

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection on the normalised √‑matrix
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # plain variance ranking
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
    # 5️⃣  Multi‑scale diffusion (average of two time‑scales)
    # ------------------------------------------------------------------
    diffused_t1 = _diffuse_average(X_norm, diff_op, t) if t > 0 else X_norm.copy()
    t2 = max(t + 2, 1)                # a slightly longer walk
    diffused_t2 = _diffuse_average(X_norm, diff_op, t2) if t2 > 0 else X_norm.copy()
    diffused = (diffused_t1 + diffused_t2) / 2.0

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )
    # Clip negative artefacts from the SVD reconstruction
    lowrank = np.maximum(lowrank, 0.0)

    # ------------------------------------------------------------------
    # 7️⃣  Gene‑wise weighting of diffusion vs low‑rank component
    # ------------------------------------------------------------------
    combined = _genewise_combine(diffused, lowrank, X_norm)

    # ------------------------------------------------------------------
    # 8️⃣  Row‑normalise again (required for the inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 9️⃣  Optional blending with the *raw* normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        # Blending mirrors the original MAGIC implementation.
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    # 1) Undo the row‑normalisation in √‑space
    sqrt_counts = combined_norm * libsize_sqrt[:, None]      # (cells × genes)
    # 2) Square and subtract the Anscombe constant to return to count‑scale
    denoised = np.square(sqrt_counts) - sqrt_const
    # Numerical safety – any negative entries become zero
    np.maximum(denoised, 0, out=denoised)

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
    # 1️⃣3️⃣  Final safety – enforce non‑negativity (already done)
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Return dense array (same shape as input)
    # ------------------------------------------------------------------
    return denoised
