# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑optimized)
# --------------------------------------------------------------
#  Author:  OpenAI – 2024‑12‑10 (extended)
#  Requirements: numpy, scipy, scprep, graphtools, scanpy,
#                scikit‑learn, anndata, sklearn
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from typing import Optional, Tuple, Iterable


# --------------------------------------------------------------
#  Helper functions (top‑level, stateless)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Simple Seurat‑like HVG selection based on mean‑dispersion.
    Returns the column indices of the selected genes.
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
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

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
    cur = data.astype(np.float32, copy=True)          # (cells × genes)
    const_part = (1.0 - alpha) * data

    for _ in range(max_iter):
        nxt = diff_op.dot(cur)                # sparse·dense → dense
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
    Scale columns of ``X_target`` so that column means match those of
    ``X_reference``.  Columns are then re‑normalised to unit row‑sums.
    """
    mu_ref = X_reference.mean(axis=0)
    mu_tar = X_target.mean(axis=0)
    scale = mu_ref / (mu_tar + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    X_target = X_target * scale[None, :]

    row_sums = X_target.sum(axis=1, keepdims=True)
    X_target = X_target / np.maximum(row_sums, eps)
    return X_target


def _inverse_sqrt_transform(
    X_norm: np.ndarray,
    libsize_sqrt: np.ndarray,
    sqrt_const: float = 0.5,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Inverse of the sqrt‑variance‑stabilisation used in the forward pass.
    ``X_norm`` is assumed to be row‑stochastic (rows sum to 1) in sqrt‑space.
    ``libsize_sqrt`` contains Σ√(X + c) for each cell.
    Returns an estimate of the original raw counts (non‑negative, float64).
    """
    # (cells × genes)  →  (cells × genes)
    # multiply by the per‑cell library size in sqrt‑space
    X_sqrt_hat = X_norm * libsize_sqrt[:, None]          # sqrt(X + c)
    # square and subtract the constant used in the forward transform
    X_hat = np.square(X_sqrt_hat) - sqrt_const
    # numerical safety
    np.maximum(X_hat, 0, out=X_hat)
    return X_hat


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    t: Optional[int] = None,                # kept for backward compatibility only
    n_pca: Optional[int] = None,
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    # low‑rank (SVD) hyper‑parameters
    lowrank_k: int = 50,
    # diffusion‑with‑restart hyper‑parameters
    rwr_alpha: float = 0.8,
    rwr_max_iter: int = 12,
    # post‑processing
    blend_alpha: float = 0.85,
    beta_shrink: float = 0.03,
    shrink_thresh: float = 0.5,
    scale_columns: bool = True,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.5,
    preserve_gene_means: bool = True,
    gene_mean_clip: float = 5.0,
    double_pass: bool = True,
    verbose: bool = False,
    # legacy arguments (ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style pipeline.

    The steps follow the “reversed‑normalisation” trick that is essential for a
    good Poisson loss:

    1. √‑variance‑stabilising transform (Anscombe‑like).
    2. Row‑wise library‑size normalisation in √‑space.
    3. (Optional) HVG selection – if ``n_hvg`` is ``None`` all genes are used.
    4. Build a cell‑cell k‑NN graph (PCA → adaptive diffusion).
    5. Random‑walk‑with‑restart diffusion.
    6. Optional second diffusion pass on the freshly smoothed data.
    7. Truncated‑SVD low‑rank reconstruction.
    8. Gene‑wise variance weighting to merge diffusion & low‑rank results.
    9. (Optional) column‑mean preservation.
   10. Row normalisation.
   11. Blending with the original normalised matrix.
   12. Exact inverse √‑transform (minus the constant) → estimated raw counts.
   13. Optional column‑wise rescaling to match original gene totals.
   14. Conditional shrinkage of very small positive values.
   15. Clip to non‑negative and return a dense ``float64`` array.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks and defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float32 (memory‑friendly, sufficient precision)
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # Dynamically set defaults for a typical PBMC dataset
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    if t is None:
        t = 3                       # retained for compatibility, not used
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    # By default we keep **all** genes for the graph
    if n_hvg is None:
        n_hvg = n_genes
    if n_pca is None:
        n_pca = min(30, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] params → knn:", knn,
              "decay:", decay,
              "n_pca:", n_pca,
              "lowrank_k:", lowrank_k,
              "rwr_alpha:", rwr_alpha)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows → 1)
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
        # simple variance ranking fallback
        if n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG count:", hvgs.size)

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
    diff_op = graph.diff_op           # (cells × cells) row‑stochastic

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
    # 6️⃣  Optional second diffusion pass on the smoothed matrix
    # ------------------------------------------------------------------
    if double_pass:
        # Build a new graph on the already‑diffused data – this usually
        # refines neighbourhoods without a large extra cost.
        graph2 = graphtools.Graph(
            diffused[:, hvgs],
            n_pca=n_pca if X_graph.shape[1] > n_pca else None,
            knn=knn,
            knn_max=knn_max,
            decay=decay,
            thresh=1e-4,
            random_state=rnd,
            n_jobs=n_jobs,
            verbose=0,
        )
        diff_op2 = graph2.diff_op
        diffused = _diffuse_random_walk_restart(
            diffused,
            diff_op2,
            alpha=rwr_alpha,
            max_iter=rwr_max_iter,
            tol=1e-5,
        )

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 8️⃣  Gene‑wise variance weighting when merging diffusion & low‑rank
    # ------------------------------------------------------------------
    eps = 1e-12
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)
    weight_low = var_low / (var_low + var_diff + eps)   # (genes,)
    weight_low = weight_low[None, :]                    # broadcast to (1, genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # ------------------------------------------------------------------
    # 9️⃣  Optional gene‑mean preservation (keeps global gene totals)
    # ------------------------------------------------------------------
    if preserve_gene_means:
        combined = _preserve_gene_means(
            combined,
            X_norm,
            clip=gene_mean_clip,
        )

    # ------------------------------------------------------------------
    # 🔟  Row normalisation (required before inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional blending with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Exact inverse √‑transform → estimated raw counts
    # ------------------------------------------------------------------
    denoised = _inverse_sqrt_transform(
        combined_norm,
        libsize_sqrt,
        sqrt_const=sqrt_const,
        eps=eps,
    )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Optional gene‑wise rescaling to preserve original gene totals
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
    # 1️⃣4️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning array of shape",
              denoised.shape)

    # Return dense float64 array (same shape as input)
    return denoised.astype(np.float64, copy=False)
