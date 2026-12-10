# --------------------------------------------------------------
#  magic‑v2 denoiser – improved version
# --------------------------------------------------------------
#  Author:  OpenAI – 2026‑12‑10 (enhanced for lower MSE)
#  Requirements: numpy, scipy, scprep, graphtools, scanpy,
#                scikit‑learn, anndata, sklearn
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
import anndata
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from typing import Optional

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
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # keep top n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _select_hvg_scanpy(
    X_norm: np.ndarray,
    n_hvg: int,
) -> np.ndarray:
    """
    Scanpy‑based HVG selection (Seurat‑v3 flavour).
    Returns the column indices of the selected genes.
    Falls back to dispersion‐based selection if something goes wrong.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    try:
        adata = anndata.AnnData(X=X_norm)
        sc.pp.highly_variable_genes(
            adata,
            n_top_genes=n_hvg,
            flavor="seurat_v3",
            batch_key=None,
            inplace=True,
        )
        hvgs = np.where(adata.var["highly_variable"])[0]
        if hvgs.size < n_hvg:
            # fallback to dispersion if not enough were found
            raise ValueError("Insufficient HVGs")
        return hvgs
    except Exception:  # pragma: no cover
        # safe fallback
        return _select_hvg_dispersion(X_norm, n_hvg)


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Truncated‑SVD low‑rank reconstruction.
    Returns a non‑negative approximation (negative values are set to zero).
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
    # ALRA‑style non‑negativity
    np.maximum(approx, 0, out=approx)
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
        nxt = diff_op.dot(cur)                # sparse·dense → dense
        nxt = alpha * nxt + const_part
        if np.max(np.abs(nxt - cur)) < tol:
            cur = nxt
            break
        cur = nxt

    return cur.astype(np.float64, copy=False)


def _gene_dropout(X_norm: np.ndarray) -> np.ndarray:
    """
    Compute per‑gene dropout rates (fraction of zero entries) on a
    row‑normalised matrix.
    """
    zero_mask = X_norm == 0
    dropout = zero_mask.mean(axis=0)  # shape (genes,)
    return dropout.astype(np.float64)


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

    # renormalise rows to sum to one (required before inverse sqrt)
    row_sums = X_target.sum(axis=1, keepdims=True)
    X_target = X_target / np.maximum(row_sums, eps)
    return X_target


# --------------------------------------------------------------
#  Main denoising routine – magic_v2
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    n_pca: Optional[int] = None,
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "scanpy",          # "scanpy", "disp", or "var"
    # low‑rank (SVD) hyper‑parameters
    lowrank_k: int = 80,
    # diffusion‑with‑restart hyper‑parameters
    rwr_alpha: float = 0.8,
    rwr_max_iter: int = 8,
    # gene‑wise weighting
    dropout_exp: float = 2.0,
    # post‑processing
    blend_alpha: float = 0.90,
    beta_shrink: float = 0.03,
    shrink_thresh: float = 0.5,
    scale_columns: bool = True,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.5,
    preserve_gene_means: bool = True,
    gene_mean_clip: float = 5.0,
    verbose: bool = False,
    # legacy arguments (ignored but kept for API compatibility)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style pipeline.
    The routine follows the “reversed‑normalisation” strategy that
    is essential for a good Poisson loss, while adding a few
    refinements that improve the MSE on PBMC data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, n_pca, decay, knn_max : int / float, optional
        Graph construction hyper‑parameters.
    n_hvg : int, optional
        Number of highly‑variable genes used for graph construction.
    hvg_method : {{'scanpy', 'disp', 'var'}}
        Strategy for HVG selection.
    lowrank_k : int, default 80
        Rank for the truncated‑SVD reconstruction.
    rwr_alpha, rwr_max_iter : float / int
        Random‑walk‑with‑restart diffusion parameters.
    dropout_exp : float, default 2.0
        Exponent that modulates the low‑rank weight by dropout rate.
    blend_alpha : float, default 0.90
        Weight of the processed matrix when blending with the raw
        normalised matrix (higher → more reliance on processed data).
    beta_shrink, shrink_thresh : float
        Parameters for conditional shrinking of tiny positive values.
    scale_columns, column_scale_clip : bool / float
        Whether to rescale gene‑wise totals to match the original
        library and how strongly to clip the scaling factors.
    sqrt_const : float
        Constant added before the √ variance‑stabilising transform.
    preserve_gene_means : bool
        If True, gene‑wise means after diffusion are matched to the
        original normalised matrix.
    gene_mean_clip : float
        Clip for the gene‑wise mean‑preserving scaling.
    verbose : bool
        Print intermediate information.
    random_state : int, optional
        Seed for reproducible graph and SVD construction.
    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised counts (same shape as input).
    """
    # ------------------------------------------------------------------
    # 0️⃣ Basic checks and defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float32 (memory‑friendly) and store shape
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # Dynamic defaults tuned for a typical PBMC dataset
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "n_pca:", n_pca,
              "lowrank_k:", lowrank_k,
              "blend_alpha:", blend_alpha)

    # ------------------------------------------------------------------
    # 1️⃣ √‑variance‑stabilising transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣ Library‑size normalisation in √‑space (rows → 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # each row sums to 1

    # ------------------------------------------------------------------
    # 3️⃣ HVG selection (graph construction only)
    # ------------------------------------------------------------------
    if hvg_method == "scanpy":
        hvgs = _select_hvg_scanpy(X_norm, n_hvg)
    elif hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] #HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣ Build cell‑cell graph (fast PCA internally)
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
    # 5️⃣ Random‑walk‑with‑restart diffusion
    # ------------------------------------------------------------------
    diffused = _diffuse_random_walk_restart(
        X_norm,
        diff_op,
        alpha=rwr_alpha,
        max_iter=rwr_max_iter,
        tol=1e-5,
    )

    # ------------------------------------------------------------------
    # 6️⃣ Low‑rank (truncated‑SVD) approximation of the full matrix
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 7️⃣ Gene‑wise weighting of diffusion vs. low‑rank
    # ------------------------------------------------------------------
    eps = 1e-12
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)

    # Base weight derived from relative variance
    base_weight = var_low / (var_low + var_diff + eps)   # (genes,)

    # Dropout‑aware modulation – genes with many zeros keep more diffusion
    dropout_rate = _gene_dropout(X_norm)                # (genes,)
    weight_low = base_weight * np.power(1.0 - dropout_rate, dropout_exp)
    weight_low = np.clip(weight_low, eps, 1.0 - eps)    # stay in (0,1)
    weight_low = weight_low[None, :]                    # shape (1, genes)

    # Combine the two reconstructions
    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # ------------------------------------------------------------------
    # 8️⃣ Optional gene‑mean preservation
    # ------------------------------------------------------------------
    if preserve_gene_means:
        combined = _preserve_gene_means(
            combined,
            X_norm,
            clip=gene_mean_clip,
        )

    # ------------------------------------------------------------------
    # 9️⃣ Re‑normalise rows (required before inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # ------------------------------------------------------------------
    # 🔟 Blend with the original normalised matrix (controlled by blend_alpha)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    # combined_norm lives in the *normalized* sqrt‑space.
    # Undo the sqrt‑transform (square) and rescale with the original
    # Σ√(X + c) per cell.
    denoised = np.square(combined_norm)            # (√‑space)² ≈ raw counts + c
    denoised = denoised * libsize_sqrt[:, None]    # broadcast to rows

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Optional gene‑wise rescaling to preserve original gene totals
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
    # 1️⃣3️⃣ Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # Return dense float64 array (same shape as the input)
    return denoised.astype(np.float64, copy=False)
