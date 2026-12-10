# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser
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
import anndata
from sklearn.decomposition import TruncatedSVD
from sklearn.utils import check_random_state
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

    # bin by log‑mean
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

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _select_hvg_scanpy(
    X_norm: np.ndarray,
    n_hvg: int,
    flavor: str = "seurat_v3",
) -> np.ndarray:
    """
    HVG selection using Scanpy’s highly_variable_genes routine.
    Works on a normalized matrix (any scale – we keep the values as‑is).
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Scanpy expects an AnnData object
    adata = anndata.AnnData(X=X_norm.astype(np.float64, copy=False))
    # A light normalization + log1p is required by the HVG routine
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=n_hvg,
        flavor=flavor,
        subset=False,
        verbose=False,
    )
    hvgs = np.where(adata.var["highly_variable"])[0]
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


def _diffuse_power(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_steps: int,
) -> np.ndarray:
    """
    Apply the diffusion operator `diff_op` exactly `n_steps` times:
        X → P^n_steps X
    """
    cur = data.astype(np.float32, copy=True)
    for _ in range(n_steps):
        cur = diff_op.dot(cur)
    return cur.astype(np.float64, copy=False)


def _merge_lowrank_diffused(
    lowrank: np.ndarray,
    diffused: np.ndarray,
    dropout: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Gene‑wise convex combination of a low‑rank reconstruction and a
    diffusion result.
    Weight for the low‑rank part increases with the gene’s dropout
    rate (i.e. more zeros → rely more on the global low‑rank signal).
    """
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)

    # dropout is a fraction in [0,1]; we give it a multiplicative effect
    weight_low = (var_low * dropout) / (var_low * dropout + var_diff * (1.0 - dropout) + eps)
    weight_low = np.clip(weight_low, 0.0, 1.0)          # safety
    weight_low = weight_low[None, :]                  # broadcast to (1, genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)
    return combined


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    t: int = 3,                     # number of power‑diffusion steps
    n_pca: Optional[int] = None,
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "scanpy",    # "scanpy" or "disp"
    # low‑rank approximation
    lowrank_k: int = 30,
    # random‑walk‑restart diffusion
    rwr_alpha: float = 0.8,
    rwr_max_iter: int = 8,
    # blending power‑diffusion with the restart diffusion
    beta_power: float = 0.3,        # weight given to the fixed‑step diffusion
    # post‑processing
    blend_alpha: float = 0.85,      # weight for combined matrix vs original
    beta_shrink: float = 0.03,
    shrink_thresh: float = 0.7,
    sqrt_const: float = 0.5,
    preserve_gene_means: bool = True,
    gene_mean_clip: float = 5.0,
    scale_columns: bool = False,
    column_scale_clip: float = 5.0,
    # misc
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline that respects the “reversed‑normalisation” trick (critical for
    the Poisson loss constraint) while improving the log‑normalised MSE.
    Returns a dense ``float64`` array of the same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float32 early (memory‑friendly)
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # Auto‑tuned defaults (typical PBMC)
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] params → knn:", knn, "t:", t,
              "lowrank_k:", lowrank_k, "beta_power:", beta_power)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const).astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows → 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        target_sum=1.0,
        return_library_size=True,
    )
    X_norm = X_norm.astype(np.float32, copy=False)   # ensure consistency

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection – only for graph construction
    # ------------------------------------------------------------------
    if hvg_method == "scanpy":
        hvgs = _select_hvg_scanpy(X_norm, n_hvg)
    else:
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)

    if verbose:
        print("[magic_denoise] number of HVGs used for graph:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (fast PCA internally)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn * 3,
        decay=0.5,
        metric="cosine",
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                     # row‑stochastic sparse matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion – random‑walk‑restart + power‑diffusion
    # ------------------------------------------------------------------
    diffused_rwr = _diffuse_random_walk_restart(
        X_norm,
        diff_op,
        alpha=rwr_alpha,
        max_iter=rwr_max_iter,
        tol=1e-5,
    )
    diffused_pow = _diffuse_power(
        X_norm,
        diff_op,
        n_steps=t,
    )
    diffused = (1.0 - beta_power) * diffused_rwr + beta_power * diffused_pow

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )
    lowrank = lowrank.astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # 7️⃣  Gene‑wise dropout‑aware merging of low‑rank & diffusion
    # ------------------------------------------------------------------
    dropout = (X_arr == 0).mean(axis=0).astype(np.float32, copy=False)  # (genes,)
    combined = _merge_lowrank_diffused(
        lowrank,
        diffused,
        dropout,
    )

    # ------------------------------------------------------------------
    # 8️⃣  Optional preservation of gene‑wise means
    # ------------------------------------------------------------------
    if preserve_gene_means:
        combined = _preserve_gene_means(
            combined,
            X_norm,
            clip=gene_mean_clip,
        )

    # ------------------------------------------------------------------
    # 9️⃣  Row‑wise normalisation (required before inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 🔟  Optional blending with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    denoised = np.square(combined_norm)               # back to sqrt‑space (still normalised)
    denoised = denoised * libsize_sqrt[:, None]      # undo the √‑library‑size normalisation

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional gene‑wise scaling to match raw totals (helps Poisson)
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

    # Return dense float64 array to match downstream expectations
    return denoised.astype(np.float64, copy=False)
