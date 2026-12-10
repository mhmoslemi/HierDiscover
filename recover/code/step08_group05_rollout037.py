# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser for scRNA‑seq
# --------------------------------------------------------------
#  Author:  OpenAI – 2024‑12‑10 (improved MSE)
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
from typing import Optional, Tuple

# ------------------------------------------------------------------
#  Helper functions (must be top level – no closures)
# ------------------------------------------------------------------

def _anscombe_transform(X: np.ndarray, const: float = 3.0 / 8.0) -> np.ndarray:
    """
    Apply the Anscombe variance‑stabilising transform:
        Y = 2 * sqrt( X + const )
    Parameters
    ----------
    X : np.ndarray, raw integer counts (any non‑negative dtype)
    const : float, default 3/8 ≈ 0.375
    
    Returns
    -------
    Y : np.ndarray, same shape, dtype float32
    """
    # keep as float32 to save memory
    X = np.asarray(X, dtype=np.float32, copy=False)
    return 2.0 * np.sqrt(X + const)


def _inverse_anscombe(Y: np.ndarray, const: float = 3.0 / 8.0) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform:
        X̂ = (Y/2)^2 - const
    Returned values are clipped to be ≥ 0.
    """
    Y = np.asarray(Y, dtype=np.float32, copy=False)
    X_hat = (Y * 0.5) ** 2 - const
    np.maximum(X_hat, 0.0, out=X_hat)
    return X_hat


def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Simple Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑
    dispersion.  Returns column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    disp = gene_vars / (gene_means + eps)

    # Bin genes by log10(mean) and compute a z‑score of dispersion inside each bin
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


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Truncated‑SVD low‑rank reconstruction (randomised algorithm).
    Returns a dense matrix of the same shape as X.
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
    return approx.astype(np.float32, copy=False)


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """
    For 0 < x < thresh apply   x → x²/(x+β);   zeros stay zero.
    This non‑linear shrinkage reduces low‑level noise.
    """
    X = np.asarray(X, dtype=np.float32, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float32)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[large_mask] = X[large_mask]
    return out


def _gene_dropout(X_norm: np.ndarray) -> np.ndarray:
    """
    Compute per‑gene dropout (fraction of zero entries).
    X_norm is expected to be row‑normalised (rows sum to 1).
    """
    zero_mask = X_norm == 0
    return zero_mask.mean(axis=0).astype(np.float32)


def _diffuse_random_walk_restart(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    alpha: float = 0.8,
    max_iter: int = 8,
    tol: float = 1e-5,
) -> np.ndarray:
    """
    Random‑walk‑with‑restart diffusion:
        Y ← (1‑α)·X + α·P·Y   until convergence.
    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes) – row‑normalised input.
    diff_op : sparse matrix, row‑stochastic transition matrix (n_cells × n_cells).
    alpha : restart probability (0 < α < 1).  Larger α → stronger diffusion.
    max_iter : maximum number of iterations.
    tol : early‑stopping tolerance on the max‑absolute change.
    Returns
    -------
    Y : np.ndarray, same shape as data (the steady‑state smoothed matrix).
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

    return cur.astype(np.float32, copy=False)


def _preserve_gene_means(
    X_target: np.ndarray,
    X_reference: np.ndarray,
    clip: float = 5.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Scale columns of `X_target` so that column means match those of `X_reference`.
    The scaling factors are clipped to avoid strong amplification of noisy genes.
    After scaling rows are renormalised to sum to 1 (required before the inverse
    Anscombe step).
    """
    mu_ref = X_reference.mean(axis=0)
    mu_tar = X_target.mean(axis=0)
    scale = mu_ref / (mu_tar + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    X_target = X_target * scale[None, :]

    # renormalise rows to unit sum
    row_sums = X_target.sum(axis=1, keepdims=True)
    X_target = X_target / np.maximum(row_sums, eps)
    return X_target


# ------------------------------------------------------------------
#  Main denoising routine
# ------------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    t: Optional[int] = None,                # retained for backward compatibility
    n_pca: Optional[int] = None,
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    # low‑rank (SVD) hyper‑parameters
    lowrank_k: int = 120,                    # more components than the original
    # diffusion‑with‑restart hyper‑parameters
    rwr_alpha: float = 0.8,
    rwr_max_iter: int = 8,
    # extra diffusion pass (optional, cheap)
    extra_diffusion: bool = False,
    extra_alpha: float = 0.5,
    extra_max_iter: int = 4,
    # post‑processing
    blend_alpha: float = 0.75,               # give diffusion a little more weight
    beta_shrink: float = 0.08,
    shrink_thresh: float = 0.5,
    scale_columns: bool = True,
    column_scale_clip: float = 2.0,
    sqrt_const: float = 3.0 / 8.0,           # Anscombe constant
    preserve_gene_means: bool = True,
    gene_mean_clip: float = 5.0,
    verbose: bool = False,
    # legacy arguments (ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline.

    The function follows the “reversed‑normalisation” trick that is crucial
    for a good Poisson loss:
    1️⃣  Apply the Anscombe √‑transform (variance stabilising).
    2️⃣  Row‑normalise in the transformed space.
    3️⃣  Build a k‑NN graph on HVGs (PCA‑reduced).
    4️⃣  Diffuse the full matrix with Random‑Walk‑with‑Restart.
    5️⃣  Compute a low‑rank (truncated SVD) approximation.
    6️⃣  Combine the two reconstructions with a gene‑wise dropout‑aware weight.
    7️⃣  (Optionally) preserve gene‑wise means.
    8️⃣  Row‑normalise again, optionally blend with the original normalised matrix.
    9️⃣  Invert the Anscombe transform (subtract the constant) and restore the
        original per‑cell library size.
    1️⃣0️⃣  Column‑wise rescaling to keep global gene totals realistic.
    1️⃣1️⃣  Conditional shrinkage of tiny positive values.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert any sparse‐input to dense float32 (memory‑friendly)
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # Dynamic defaults for a typical PBMC set
    if knn is None:
        knn = max(30, int(0.02 * n_cells))       # at least 30 neighbours
    if t is None:
        t = 3                                      # kept for backward compatibility
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.20 * n_genes))    # a little more HVGs than before
    if n_pca is None:
        n_pca = min(50, n_hvg)                    # slightly richer PCA space

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "decay:", decay, "n_pca:", n_pca,
              "lowrank_k:", lowrank_k, "rwr_alpha:", rwr_alpha)

    # ------------------------------------------------------------------
    # 1️⃣  Anscombe √‑transform (variance stabilising)
    # ------------------------------------------------------------------
    # Y = 2 * sqrt( X + 3/8 )
    X_sqrt = _anscombe_transform(X_arr, const=sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣  Row‑normalisation in transformed space (rows → 1)
    # ------------------------------------------------------------------
    # library_size_normalize returns rows that sum to 1 and also the original
    # row‑sums (= Σ√(X + c) per cell)
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # X_norm : (n_cells, n_genes), rows sum to 1

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (graph construction only)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # fall back to variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] #HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]               # only HVGs are used to build the graph

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (PCA + k‑NN)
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
    diff_op = graph.diff_op               # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Random‑walk‑with‑restart diffusion on the full (normalized) matrix
    # ------------------------------------------------------------------
    diffused = _diffuse_random_walk_restart(
        X_norm,
        diff_op,
        alpha=rwr_alpha,
        max_iter=rwr_max_iter,
        tol=1e-5,
    )

    # Optional cheap extra diffusion pass (helps very sparse genes)
    if extra_diffusion:
        diffused = _diffuse_random_walk_restart(
            diffused,
            diff_op,
            alpha=extra_alpha,
            max_iter=extra_max_iter,
            tol=1e-5,
        )

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Gene‑wise combination of diffusion and low‑rank reconstructions
    #     (dropout‑aware weighting)
    # ------------------------------------------------------------------
    eps = 1e-12
    var_low = np.var(lowrank, axis=0)          # per‑gene variance of low‑rank
    var_diff = np.var(diffused, axis=0)        # per‑gene variance of diffusion

    # Base weight (more variance → more reliance on low‑rank)
    base_weight = var_low / (var_low + var_diff + eps)      # (genes,)

    # Dropout‑aware modulation – sqrt dampening for high‑dropout genes
    dropout_rate = _gene_dropout(X_norm)                     # (genes,)
    weight_low = base_weight * np.sqrt(1.0 - dropout_rate)   # still in (0,1)
    weight_low = np.clip(weight_low, eps, 1.0 - eps)
    weight_low = weight_low[None, :]                         # broadcast to (1, genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑mean preservation (keeps global gene totals realistic)
    # ------------------------------------------------------------------
    if preserve_gene_means:
        combined = _preserve_gene_means(
            combined,
            X_norm,
            clip=gene_mean_clip,
        )

    # ------------------------------------------------------------------
    # 9️⃣  Row‑normalise again (required before the inverse Anscombe step)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # ------------------------------------------------------------------
    # 🔟  Optional blending with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse Anscombe transform and restore original per‑cell library scale
    # ------------------------------------------------------------------
    # combined_norm lives in the *row‑normalised* Anscombe space.
    # Undo the row normalisation using the original Σ√(X + c) per cell,
    # then apply the analytic inverse (subtract the constant).
    # Steps:
    #   Y_cell = combined_norm[cell, :] * libsize_sqrt[cell]
    #   X̂_cell = (Y_cell / 2)^2 - const
    tmp = combined_norm * libsize_sqrt[:, None]          # back to √‑space (still scaled by 2)
    denoised = _inverse_anscombe(tmp, const=sqrt_const)  # returns non‑negative float32

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Column‑wise scaling to keep original gene totals (optional)
    # ------------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)                # original total counts per gene
        den_gene_sum = denoised.sum(axis=0) + eps
        scale_factors = raw_gene_sum / den_gene_sum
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
    # 1️⃣4️⃣  Numerical safety – enforce non‑negativity and output dtype
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – output shape", denoised.shape)

    # Return dense float64 array (the evaluation code expects float‑compatible)
    return denoised.astype(np.float64, copy=False)
