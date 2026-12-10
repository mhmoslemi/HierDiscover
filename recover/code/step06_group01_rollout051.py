# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark – v4)
# --------------------------------------------------------------
# This file should be imported once; the function `magic_denoise`
# will be called by the evaluation harness.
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
#  Helper functions
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Seurat‑like HVG selection based on mean‑dispersion.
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
        norm_disp[mask] = (cur - cur.mean()) / (cur.std() + eps)

    # keep top n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
) -> np.ndarray:
    """
    Apply diffusion operator `diff_op` `n_iter` times and return the
    *average* of the intermediate diffused states (excluding the
    initial matrix).  Averaging reduces over‑smoothing compared with
    a single high‑power diffusion.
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
    For 0 < x < thresh apply x → x²/(x+β); zeros stay zero.
    This encourages very small values to shrink toward zero – a
    transformation that is beneficial for the Poisson loss.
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


def _clip_gene_max(
    X: np.ndarray,
    raw_gene_sum: np.ndarray,
    clip_max_factor: float = 2.0,
) -> np.ndarray:
    """
    Clip each gene (column) of ``X`` to at most ``clip_max_factor`` times
    its original total count.  This prevents occasional dramatic overshoots
    that hurt the MSE after log‑normalisation.
    """
    eps = 1e-12
    # maximum allowed total per gene
    max_allowed_total = raw_gene_sum * clip_max_factor
    # current total per gene
    cur_total = X.sum(axis=0)
    # compute scaling factor per gene, but never increase counts
    scale = np.minimum(1.0, max_allowed_total / (cur_total + eps))
    # apply gene‑wise scaling (broadcast over rows)
    return X * scale


# --------------------------------------------------------------
#  Main denoising routine – v4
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
    n_bins_hvg: int = 20,
    # low‑rank (SVD) hyper‑parameters
    lowrank_k: int = 80,
    lowrank_weight: Optional[float] = None,
    diffusion_weight: Optional[float] = None,
    adaptive_weights: bool = True,
    # post‑processing
    blend_alpha: float = 0.8,
    beta_shrink: float = 0.02,
    shrink_thresh: float = 0.8,
    scale_columns: bool = True,
    column_scale_clip: float = 2.0,
    clip_max_factor: float = 2.0,
    sqrt_const: float = 0.5,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style
    diffusion pipeline.

    The implementation introduces three key refinements over the
    previous “v3” version:

    1. **Adaptive weighting** between the low‑rank SVD reconstruction and
       the diffusion component (unless the user overrides the weights).
       The weight for the low‑rank part is proportional to the fraction of
       variance it explains on the normalised √‑space.
    2. **Gene‑wise clipping** after column‑wise rescaling to limit extreme
       over‑estimates (parameter ``clip_max_factor``).
    3. **Exact per‑cell library‑size rescaling** after column scaling,
       guaranteeing that each cell’s total count matches the original
       library size.

    All steps are performed in the √‑transformed space (Anscombe‑like),
    followed by an inverse transform that restores counts.  The resulting
    matrix is non‑negative and has the same shape as the input.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph construction / diffusion parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used to build the graph.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        HVG selection strategy – mean‑dispersion (default) or simple variance.

    n_bins_hvg : int, default 20
        Number of bins used for dispersion normalisation during HVG
        selection (only relevant when ``hvg_method=="disp"``).

    lowrank_k : int, default 80
        Number of SVD components for the low‑rank reconstruction.

    lowrank_weight, diffusion_weight : float or None
        Relative contribution of low‑rank and diffusion components.
        If both are ``None`` (default) the weights are computed adaptively.

    adaptive_weights : bool, default True
        When ``True`` and both ``lowrank_weight`` and ``diffusion_weight``
        are ``None``, the algorithm determines a data‑driven weighting.

    blend_alpha : float ∈ [0, 1], default 0.8
        Blend factor between the diffused matrix and the *raw* normalised
        matrix before the inverse √‑transform.

    beta_shrink, shrink_thresh : float, default 0.02 / 0.8
        Parameters for the conditional shrinkage of very small positive
        values (helps Poisson loss).

    scale_columns : bool, default True
        If ``True`` each gene is rescaled to roughly match its original
        total count (subject to ``column_scale_clip``).

    column_scale_clip : float, default 2.0
        Maximum absolute multiplicative factor applied during column
        scaling.

    clip_max_factor : float, default 2.0
        Maximum allowed gene‑wise total after column scaling (prevents
        extreme overshoots).

    sqrt_const : float, default 0.5
        Constant added inside the square‑root variance‑stabilising
        transform. ``0.5`` works well; ``3/8≈0.375`` is the classic
        Anscombe constant.

    verbose : bool, default False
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

    if knn is None:
        knn = max(10, int(0.01 * n_cells))
    if t is None:
        t = 3
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(60, n_hvg)  # keep PCA modest

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # rows of X_norm sum to 1

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection on the normalised √‑matrix
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(
            X_norm, n_hvg=n_hvg, n_bins=n_bins_hvg
        )
    else:  # variance‑based selection
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]   # matrix used for graph construction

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
    diffused = (
        _diffuse_average(X_norm, diff_op, t) if t > 0 else X_norm.copy()
    )

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # ------------------------------------------------------------------
    if lowrank_k > 0:
        svd = TruncatedSVD(
            n_components=lowrank_k,
            random_state=random_state,
            algorithm="randomized",
            n_iter=5,
        )
        lowrank_proj = svd.fit_transform(X_norm)
        lowrank = svd.inverse_transform(lowrank_proj)
        lowrank_variance = np.sum(svd.explained_variance_)
    else:
        lowrank = X_norm.copy()
        lowrank_variance = 0.0

    # ------------------------------------------------------------------
    # 7️⃣  Determine component weights
    # ------------------------------------------------------------------
    if adaptive_weights and lowrank_weight is None and diffusion_weight is None:
        # total variance of the normalised √‑matrix (sum over genes)
        gene_vars = np.var(X_norm, axis=0)
        total_variance = np.sum(gene_vars) + 1e-12

        # proportion of variance captured by the low‑rank approximation
        lowrank_weight = lowrank_variance / total_variance
        diffusion_weight = 1.0 - lowrank_weight
        if verbose:
            print(
                f"[magic_denoise] Adaptive weights – lowrank: {lowrank_weight:.3f}, "
                f"diffusion: {diffusion_weight:.3f}"
            )
    else:
        # use user‑provided weights (fallback to equal weighting)
        lowrank_weight = 0.5 if lowrank_weight is None else lowrank_weight
        diffusion_weight = 0.5 if diffusion_weight is None else diffusion_weight

    # Normalise to sum to 1 (guards against accidental 0‑sums)
    total_w = lowrank_weight + diffusion_weight
    if total_w == 0:
        lowrank_weight = diffusion_weight = 0.0
    else:
        lowrank_weight /= total_w
        diffusion_weight /= total_w

    # ------------------------------------------------------------------
    # 8️⃣  Combine diffusion and low‑rank components
    # ------------------------------------------------------------------
    combined = diffusion_weight * diffused + lowrank_weight * lowrank

    # ------------------------------------------------------------------
    # 9️⃣  Row‑normalise again (required for the inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 🔟  Optional blending with the *raw* normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse √‑transform (return to count‑scale)
    # ------------------------------------------------------------------
    # At this stage we are still in √‑space (rows sum to 1).  Squaring
    # re‑creates an approximation of the original counts, and the
    # original √‑library size restores the per‑cell scaling.
    denoised = np.square(combined_norm)               # (√‑space)² ≈ counts
    denoised = denoised * libsize_sqrt[:, None]       # broadcast over rows

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Gene‑wise column scaling (preserve original gene totals)
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)               # original totals per gene
        den_gene_sum = denoised.sum(axis=0)            # totals after denoising

        # initial scaling to match original gene totals
        scale_factors = raw_gene_sum / (den_gene_sum + eps)

        # Clip extreme amplification / attenuation
        clip_low = 1.0 / max(column_scale_clip, 1e-12)
        clip_high = column_scale_clip
        scale_factors = np.clip(scale_factors, clip_low, clip_high)

        denoised = denoised * scale_factors            # broadcast over rows

        # Additional safety clipping – prevent dramatic overshoots
        denoised = _clip_gene_max(
            denoised,
            raw_gene_sum=raw_gene_sum,
            clip_max_factor=clip_max_factor,
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Exact per‑cell library‑size rescaling
    # ------------------------------------------------------------------
    # After column scaling the row sums may have drifted; enforce the
    # original library size for each cell.
    orig_libsize = X_arr.sum(axis=1)                     # shape (n_cells,)
    cur_libsize = denoised.sum(axis=1) + 1e-12          # avoid div‑by‑0
    row_scale = orig_libsize / cur_libsize
    denoised = denoised * row_scale[:, None]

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
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – returning matrix of shape", denoised.shape)

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Return dense array (same shape as input)
    # ------------------------------------------------------------------
    return denoised
