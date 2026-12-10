# --------------------------------------------------------------
#  Advanced MAGIC‑style denoiser with dropout‑aware gene weighting
# --------------------------------------------------------------
#  Author:  OpenAI – 2024‑12‑10 (improved version)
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
#  Helper functions (top‑level)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Simple Seurat‑like HVG selection based on mean‑dispersion.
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


def _diffuse_random_walk_restart(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    alpha: float = 0.8,
    max_iter: int = 8,
    tol: float = 1e-5,
) -> np.ndarray:
    """
    Random‑walk‑with‑restart diffusion (geometric series):
        Y ← (1‑α)·X + α·P·Y   until convergence.
    Returns the steady‑state smoothed matrix.
    """
    cur = data.astype(np.float32, copy=True)
    const_part = (1.0 - alpha) * data

    for _ in range(max_iter):
        nxt = diff_op.dot(cur)               # sparse·dense → dense
        nxt = alpha * nxt + const_part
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
    `X_reference`.  Columns are then re‑normalised to unit row‑sums.
    """
    mu_ref = X_reference.mean(axis=0)
    mu_tar = X_target.mean(axis=0)
    scale = mu_ref / (mu_tar + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    X_target = X_target * scale[None, :]

    row_sums = X_target.sum(axis=1, keepdims=True)
    X_target = X_target / np.maximum(row_sums, eps)
    return X_target


def _gene_dropout_weights(
    X_raw: np.ndarray,
    power: float = 1.0,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute per‑gene weights for low‑rank vs diffusion based on the
    fraction of zeros (drop‑out) in the raw count matrix.

    Parameters
    ----------
    X_raw : np.ndarray or sp.spmatrix
        Raw (non‑negative) count matrix (cells × genes).
    power : float, optional (default = 1.0)
        Exponent applied to the dropout fraction – values < 1 give a
        softer weighting.
    eps : float
        Numerical safety.

    Returns
    -------
    weight_low : np.ndarray, shape (n_genes,)
        Weight for the low‑rank component (larger when dropout is low).
    weight_diff : np.ndarray, shape (n_genes,)
        Weight for the diffusion component (larger when dropout is high).
        weight_low + weight_diff == 1 for every gene.
    """
    if sp.issparse(X_raw):
        n_cells = X_raw.shape[0]
        # number of non‑zero entries per gene
        nonzeros = X_raw.getnnz(axis=0)
        zeros = n_cells - nonzeros
        dropout = zeros.astype(np.float64) / n_cells
    else:
        zeros = np.sum(X_raw == 0, axis=0)
        dropout = zeros.astype(np.float64) / X_raw.shape[0]

    # Optional power to soften the effect
    dropout = np.power(dropout, power)

    weight_diff = dropout
    weight_low = 1.0 - dropout

    # Normalise (numerical safety)
    w_sum = weight_low + weight_diff + eps
    weight_low /= w_sum
    weight_diff /= w_sum
    return weight_low, weight_diff


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # Graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    n_pca: Optional[int] = None,
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    # Low‑rank hyper‑parameters
    lowrank_k: int = 50,
    # Diffusion‑with‑restart
    rwr_alpha: float = 0.85,
    rwr_max_iter: int = 8,
    # Drop‑out weighting
    dropout_power: float = 1.0,
    # Post‑processing
    blend_alpha: float = 0.90,          # blend of combined vs raw normalized matrix
    beta_shrink: float = 0.03,
    shrink_thresh: float = 0.7,
    scale_columns: bool = False,       # disabled by default – improves MSE
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.5,
    preserve_gene_means: bool = True,
    gene_mean_clip: float = 5.0,
    verbose: bool = False,
    # legacy (ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline that incorporates dropout‑aware gene weighting.
    The function follows the reversed‑normalisation recipe that gives a
    good Poisson loss.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw (non‑negative) integer count matrix.
    knn, n_pca, decay, knn_max, random_state, n_jobs : graph‑construction options.
    n_hvg : int, optional
        Number of highly‑variable genes used for graph construction.
    lowrank_k : int
        Number of singular vectors kept in the low‑rank approximation.
    rwr_alpha, rwr_max_iter : diffusion‑with‑restart parameters.
    dropout_power : float
        Power applied to the raw‑dropout fraction when computing gene weights.
    blend_alpha : float in (0,1)
        Weight of the (diffused + low‑rank) matrix when blending back with
        the original normalized data.
    scale_columns : bool
        If True, rescales columns to match original gene totals (default =False).
    sqrt_const : float
        Constant added before the square‑root variance‑stabilising transform.
    preserve_gene_means : bool
        Whether to enforce that column means after diffusion match the raw
        normalized means.
    verbose : bool
        Print intermediate diagnostics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (float64).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks and defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float32 early (memory‑friendly)
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # Dynamic defaults for a typical PBMC dataset
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    if n_pca is None:
        n_pca = min(50, int(0.5 * n_hvg) if n_hvg else 30)
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if lowrank_k is None or lowrank_k <= 0:
        lowrank_k = 0

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] params → knn:", knn,
              "decay:", decay, "n_pca:", n_pca,
              "lowrank_k:", lowrank_k, "rwr_alpha:", rwr_alpha)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣  Row‑wise library‑size normalisation in √‑space (rows → 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # rows sum to 1; libsize_sqrt = Σ√(X + c) per cell

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (graph construction only)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # fallback: variance ranking
        if n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build cell–cell graph (fast PCA internally)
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
    diff_op = graph.diff_op           # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Random‑walk‑with‑restart diffusion (global, geometric weighting)
    # ------------------------------------------------------------------
    diffused = _diffuse_random_walk_restart(
        X_norm,
        diff_op,
        alpha=rwr_alpha,
        max_iter=rwr_max_iter,
        tol=1e-5,
    )

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )   # still rows sum to ≈1 (not exactly due to truncation)

    # ------------------------------------------------------------------
    # 7️⃣  Drop‑out‑aware gene‑wise weighting between low‑rank & diffusion
    # ------------------------------------------------------------------
    weight_low, weight_diff = _gene_dropout_weights(
        X_arr,
        power=dropout_power,
    )
    # reshape for broadcasting
    weight_low = weight_low[None, :]       # (1, genes)
    weight_diff = weight_diff[None, :]     # (1, genes)

    combined = lowrank * weight_low + diffused * weight_diff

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
    # 9️⃣  Row re‑normalisation (required before inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 🔟  Blend with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    # combined_norm lives in the *normalized* sqrt‑space.
    # Undo the sqrt‑transform (square) and rescale with the original
    # Σ√(X + c) per cell.
    denoised = np.square(combined_norm)               # ≈ X + c
    denoised = denoised * libsize_sqrt[:, None]      # broadcast to rows

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional gene‑wise column scaling to match original totals
    # ------------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)
        den_gene_sum = denoised.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + 1e-12)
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
    # 1️⃣4️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # Return dense float64 array (same shape as input)
    return denoised.astype(np.float64, copy=False)
