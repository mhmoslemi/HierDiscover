# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (re‑implemented)
# --------------------------------------------------------------
#  Author:  OpenAI – 2024‑12‑10 (refactored)
#  Requirements: numpy, scipy, scprep, graphtools, scanpy,
#                scikit‑learn, anndata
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
#  Helper functions (top‑level, no closures)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Simple HVG selection (Seurat‑like) based on mean‑dispersion.
    Returns column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # dispersion = var / (mean + eps)
    disp = gene_vars / (gene_means + eps)

    # Bin by log‑mean
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1

    # Z‑score within each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # Keep top n_hvg
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Truncated‑SVD low‑rank reconstruction.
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
    return approx


def _diffuse_power(
    X: np.ndarray,
    P: sp.spmatrix,
    steps: int = 3,
) -> np.ndarray:
    """
    Simple graph diffusion: repeated multiplication by the
    row‑stochastic transition matrix P (i.e. X ← P·X).
    """
    cur = X.astype(np.float32, copy=False)
    for _ in range(steps):
        cur = P.dot(cur)
    return cur.astype(np.float64, copy=False)


def _diffuse_random_walk_restart(
    X: np.ndarray,
    P: sp.spmatrix,
    alpha: float = 0.8,
    max_iter: int = 8,
    tol: float = 1e-5,
) -> np.ndarray:
    """
    Random‑walk‑with‑restart diffusion (geometric series):
        Y ← (1‑α)·X + α·P·Y   until convergence.
    """
    cur = X.astype(np.float32, copy=False)
    const = (1.0 - alpha) * X

    for _ in range(max_iter):
        nxt = P.dot(cur)
        nxt = alpha * nxt + const
        if np.max(np.abs(nxt - cur)) < tol:
            cur = nxt
            break
        cur = nxt

    return cur.astype(np.float64, copy=False)


def _preserve_gene_means(
    X_target: np.ndarray,
    X_reference: np.ndarray,
    clip: float = 5.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Scale columns of `X_target` so that column means match those of
    `X_reference`.  Afterwards rows are renormalised to sum to one.
    """
    mu_ref = X_reference.mean(axis=0)
    mu_tar = X_target.mean(axis=0)
    scale = mu_ref / (mu_tar + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    X_target = X_target * scale[None, :]

    row_sums = X_target.sum(axis=1, keepdims=True)
    X_target = X_target / np.maximum(row_sums, eps)
    return X_target


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """
    For 0 < x < thresh apply   x → x²/(x+β);   zeros stay zero.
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


def _inverse_sqrt_transform(
    X_norm: np.ndarray,
    libsize_sqrt: np.ndarray,
    sqrt_const: float = 0.5,
) -> np.ndarray:
    """
    Undo the sqrt‑variance‑stabilising transform and the library‑size
    normalisation performed in the forward pass.

    Steps:
        1. Multiply by the original sqrt‑library size (undo row‑norm).
        2. Square → (X + const).
        3. Subtract the constant used in the sqrt transform.
        4. Clip to non‑negative.
    """
    # 1. undo row‑normalisation
    X_sqrt_est = X_norm * libsize_sqrt[:, None]

    # 2. square
    X_est = np.square(X_sqrt_est)

    # 3. subtract constant (if any)
    if sqrt_const != 0.0:
        X_est = X_est - sqrt_const

    # 4. non‑negative
    np.maximum(X_est, 0, out=X_est)
    return X_est


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    t: Optional[int] = None,                # diffusion steps (MAGIC‑style)
    n_pca: Optional[int] = None,
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    # low‑rank (SVD) hyper‑parameters
    lowrank_k: int = 30,
    # diffusion‑with‑restart (optional)
    use_rwr: bool = False,
    rwr_alpha: float = 0.8,
    rwr_max_iter: int = 8,
    # post‑processing
    blend_alpha: float = 1.0,          # 1.0 → no blending with raw
    beta_shrink: float = 0.0,          # set >0 to enable conditional shrinkage
    shrink_thresh: float = 0.7,
    scale_columns: bool = True,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.5,
    preserve_gene_means: bool = True,
    gene_mean_clip: float = 5.0,
    verbose: bool = False,
    # legacy arguments (ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style
    pipeline that respects the “reversed‑normalisation” trick essential
    for low Poisson loss.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw count matrix (can be sparse).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (imputed) count matrix.
    """
    rnd = check_random_state(random_state)

    # ------------------------------------------------------------------
    # 0️⃣  Input handling & default hyper‑parameters
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # sensible defaults for a typical PBMC dataset
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    if t is None:
        t = 3                     # classic MAGIC diffusion time
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] params → knn:", knn,
              "t:", t, "decay:", decay, "n_pca:", n_pca,
              "lowrank_k:", lowrank_k, "blend_alpha:", blend_alpha,
              "use_rwr:", use_rwr)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising sqrt transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣  Row‑wise library‑size normalisation in sqrt‑space
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # rows sum to 1, libsize_sqrt = Σ√(X + c) per cell

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene (HVG) selection (graph construction only)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # simple variance fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG count:", hvgs.size)

    X_graph = X_norm[:, hvgs]          # matrix used for graph construction

    # ------------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (fast PCA internally)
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
    P = graph.diff_op                  # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion (either classic power‑diffusion or RWR)
    # ------------------------------------------------------------------
    if use_rwr:
        diffused = _diffuse_random_walk_restart(
            X_norm,
            P,
            alpha=rwr_alpha,
            max_iter=rwr_max_iter,
            tol=1e-5,
        )
    else:
        diffused = _diffuse_power(
            X_norm,
            P,
            steps=t,
        )

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Gene‑wise variance weighting for merging diffusion & low‑rank
    # ------------------------------------------------------------------
    eps = 1e-12
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)
    weight_low = var_low / (var_low + var_diff + eps)   # (genes,)
    weight_low = weight_low[None, :]                    # broadcast

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑mean preservation
    # ------------------------------------------------------------------
    if preserve_gene_means:
        combined = _preserve_gene_means(
            combined,
            X_norm,
            clip=gene_mean_clip,
        )

    # ------------------------------------------------------------------
    # 9️⃣  Row‑normalise before inverse transform
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # ------------------------------------------------------------------
    # 🔟  Optional blending with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse √‑transform (undo library‑size normalisation first,
    #        then square, finally subtract the constant)
    # ------------------------------------------------------------------
    denoised = _inverse_sqrt_transform(combined_norm, libsize_sqrt, sqrt_const)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional gene‑wise scaling to match original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)
        den_gene_sum = denoised.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors[None, :]

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Final safety – enforce non‑negativity and return float64
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    return denoised.astype(np.float64, copy=False)
