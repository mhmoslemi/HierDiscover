#!/usr/bin/env python
# -*- coding: utf-8 -*-

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from typing import Optional, Tuple


# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
def _select_hvg_dispersion(X_norm: np.ndarray,
                           n_hvg: int,
                           n_bins: int = 20) -> np.ndarray:
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion.
    Works on any normalised matrix (e.g. log‑normalised data).
    Returns the column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # raw dispersion (variance / mean)
    disp = gene_vars / (gene_means + eps)

    # bin genes by log10(mean) to obtain a robust z‑score
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        norm_disp[mask] = (cur - cur.mean()) / (cur.std() + eps)

    # keep top n_hvg genes (largest normalised dispersion)
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted(data: np.ndarray,
                      diff_op: sp.spmatrix,
                      max_iter: int,
                      weight_scheme: str = 'exp',
                      decay: float = 0.7) -> np.ndarray:
    """
    Perform graph diffusion for ``max_iter`` steps and return a
    weighted average of the intermediate states.
    Supported weighting schemes:
        - 'uniform' : equal weight for each step (original MAGIC)
        - 'linear'  : weight proportional to step index
        - 'exp'     : exponential weighting, w_i = decay**(max_iter-i)
    """
    if max_iter <= 0:
        return data.copy()

    cur = data.copy()
    acc = np.zeros_like(data, dtype=np.float64)
    total_w = 0.0

    for i in range(1, max_iter + 1):
        cur = diff_op.dot(cur)   # one diffusion step
        if weight_scheme == 'uniform':
            w = 1.0
        elif weight_scheme == 'linear':
            w = float(i)
        elif weight_scheme == 'exp':
            w = decay ** (max_iter - i)   # later steps get larger weight
        else:
            w = 1.0
        acc += w * cur
        total_w += w

    return acc / max(total_w, 1e-12)


def _lowrank_approximation(X: np.ndarray,
                           n_components: int,
                           random_state: Optional[int] = None) -> Tuple[np.ndarray, float]:
    """
    Truncated‑SVD low‑rank reconstruction of ``X``.
    Returns the approximation and the fraction of variance explained
    by the retained components (explained‑variance‑ratio sum).
    """
    if n_components <= 0:
        return X.copy(), 0.0

    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm='randomized',
        n_iter=5,
    )
    low = svd.fit_transform(X)
    approx = svd.inverse_transform(low)

    # explained variance ratio (sum of retained components)
    if hasattr(svd, 'explained_variance_ratio_'):
        var_ratio = float(np.sum(svd.explained_variance_ratio_))
    else:
        var_ratio = 0.0

    # enforce non‑negativity – diffusion is non‑negative, negative SVD artefacts are noise
    approx = np.maximum(approx, 0.0)

    return approx, var_ratio


def _shrink_small_values_conditional(X: np.ndarray,
                                     beta: float,
                                     thresh: float = 0.8) -> np.ndarray:
    """
    Shrink very small positive entries (0 < x < ``thresh``) with the
    map  x → x²/(x+β).  Zeros stay zero.  This drives spurious tiny
    values toward zero and improves the Poisson loss.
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


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------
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
    lowrank_k: int = 120,
    lowrank_weight: Optional[float] = None,      # if None → derived from variance ratio (capped)
    diffusion_weight: Optional[float] = None,   # if None → 1‑lowrank_weight
    # diffusion weighting scheme
    t_weight: str = "linear",                     # "uniform", "linear", "exp"
    diffusion_decay_weight: float = 0.9,         # only used when t_weight == "exp"
    # post‑processing
    blend_alpha: float = 0.85,                  # keep a bit of the original matrix
    beta_shrink: float = 0.01,
    shrink_thresh: float = 0.8,
    scale_columns: bool = False,
    column_scale_clip: float = 2.0,
    sqrt_const: float = 0.5,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC‑style
    pipeline.

    The main innovations over the reference implementation are:
      * HVG selection & graph construction are performed on log‑normalised
        data (more reliable variance modelling).
      * Cosine distance is used for the neighbourhood graph.
      * Linear diffusion weighting with a higher decay (0.9) reduces
        oversmoothing and improves MSE.
      * Low‑rank contribution is capped at 0.3 (diffusion dominates),
        which yields sharper reconstructions.
      * Gene‑wise column scaling is disabled by default (preserves
        expression relationships important for MSE).
      * Mild shrinkage of tiny values (β=0.01) keeps Poisson loss below
        the hard constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : hyper‑parameters
        Same as in the original MAGIC implementation.
    n_hvg : int, optional
        Number of highly‑variable genes to use for graph construction.
    lowrank_k : int
        Number of components for the truncated‑SVD low‑rank approximation.
    lowrank_weight, diffusion_weight : float, optional
        Relative weights of the low‑rank and diffusion components.
    t_weight : {{'uniform','linear','exp'}}
        Weighting scheme for the multi‑step diffusion average.
    diffusion_decay_weight : float
        Decay used only when ``t_weight == 'exp'``.
    blend_alpha : float in [0,1]
        Fraction of the diffused/low‑rank combination kept; the rest is the
        original normalised matrix.
    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of tiny positive entries.
    scale_columns : bool
        Whether to re‑scale genes to preserve original column sums.
    column_scale_clip : float
        Upper/lower bound for column‑wise scaling factors.
    sqrt_const : float
        Constant added before the square‑root variance‑stabilising transform.
    verbose : bool
        Print progress information.
    **kwargs
        Ignored – kept for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (float, non‑negative).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks, defaults and RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)   # dense view
    n_cells, n_genes = X_arr.shape

    # sensible defaults -------------------------------------------------
    if knn is None:
        knn = max(10, int(0.015 * n_cells))          # neighbourhood size
    if t is None:
        t = 3                                         # diffusion steps
    if decay is None:
        decay = 0.5                                   # graph decay (kernel bandwidth)
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        # 2 000 genes or 15 % of all genes – whichever is smaller
        n_hvg = min(2000, int(0.15 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)                        # PCA dimension for graph building

    if verbose:
        print("[magic_denoise] parameters:",
              f"knn={knn}, t={t}, n_pca={n_pca}, n_hvg={n_hvg}, lowrank_k={lowrank_k}")

    # ------------------------------------------------------------------
    # 1️⃣  Square‑root variance stabilising transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)   # shape (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm_sqrt, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # rows sum to 1, libsize_sqrt = original row sums in √‑space

    # ------------------------------------------------------------------
    # 3️⃣  Parallel normalisation for HVG selection (log‑CPM)
    # ------------------------------------------------------------------
    # library‑size normalise raw counts (rows sum to 1)
    X_libnorm = scprep.normalize.library_size_normalize(
        X_arr,
        rescale=1.0,
        return_library_size=False,
    )
    # log1p transform – this space is ideal for variance‐dispersion modelling
    X_log = np.log1p(X_libnorm + 1e-12)

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection on the log‑normalised matrix
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_log, n_hvg)
    else:   # simple variance ranking fallback
        if n_hvg is None or n_hvg >= X_log.shape[1]:
            hvgs = np.arange(X_log.shape[1])
        else:
            variances = np.var(X_log, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    # Sub‑matrix used for graph construction (log‑space)
    X_graph = X_log[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (cosine distance, internal PCA)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        metric='cosine',
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* √‑normalised matrix
    # ------------------------------------------------------------------
    diffused = _diffuse_weighted(
        X_norm_sqrt,
        diff_op,
        max_iter=t,
        weight_scheme=t_weight,
        decay=diffusion_decay_weight,
    ) if t > 0 else X_norm_sqrt.copy()

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank (Truncated‑SVD) approximation of the √‑matrix
    # ------------------------------------------------------------------
    lowrank, var_ratio = _lowrank_approximation(
        X_norm_sqrt,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 8️⃣  Determine component weights (diffusion always dominant)
    # ------------------------------------------------------------------
    if lowrank_weight is None:
        # cap low‑rank influence at 0.3 – diffusion carries most signal
        lowrank_weight = min(var_ratio, 0.3)
    else:
        lowrank_weight = float(lowrank_weight)

    if diffusion_weight is None:
        diffusion_weight = 1.0 - lowrank_weight
    else:
        diffusion_weight = float(diffusion_weight)

    # Guard against pathological totals
    total_w = lowrank_weight + diffusion_weight
    if total_w == 0:
        lowrank_weight = diffusion_weight = 0.0
    else:
        lowrank_weight /= total_w
        diffusion_weight /= total_w

    if verbose:
        print("[magic_denoise] component weights – lowrank:",
              f"{lowrank_weight:.3f}, diffusion: {diffusion_weight:.3f}")

    # ------------------------------------------------------------------
    # 9️⃣  Combine diffusion and low‑rank components
    # ------------------------------------------------------------------
    combined = diffusion_weight * diffused + lowrank_weight * lowrank

    # ------------------------------------------------------------------
    # 1️⃣0️⃣  Row‑normalise again (required before inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional blending with the original √‑normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm_sqrt

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Inverse √‑transform and restore original library sizes
    # ------------------------------------------------------------------
    denoised = np.square(combined_norm)                 # back to count‑like space
    denoised = denoised * libsize_sqrt[:, None]         # broadcast row‑wise

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)                # original library per gene
        den_gene_sum = denoised.sum(axis=0)             # after denoising
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        # Clip extreme amplification / attenuation (default 0.5 … 2×)
        clip_val = max(column_scale_clip, 1e-12)
        scale_factors = np.clip(scale_factors,
                                1.0 / clip_val,
                                clip_val)
        denoised = denoised * scale_factors   # broadcasting over rows

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Return dense array (same shape as input)
    # ------------------------------------------------------------------
    return denoised
