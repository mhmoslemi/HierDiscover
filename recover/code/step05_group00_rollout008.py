# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC benchmark – v3)
# --------------------------------------------------------------
#  Author:  OpenAI ChatGPT
#  Date:    2026‑12‑10
# --------------------------------------------------------------

from __future__ import annotations

import typing as _t
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# ----------------------------------------------------------------------
#  Helper utilities (all top‑level)
# ----------------------------------------------------------------------


def _anscombe_transform(X: np.ndarray, const: float = 0.375) -> np.ndarray:
    """
    Anscombe‑type variance‐stabilising transform for Poisson data:
        y = sqrt(x + const)
    """
    return np.sqrt(X + const)


def _inverse_anscombe(Y: np.ndarray, const: float = 0.375) -> np.ndarray:
    """
    Inverse of the Anscombe transform (approximate):
        x̂ = (y² – const)² / (y² + const)
    The simple square (y² – const) works well for our downstream scaling.
    """
    # We simply use y² – const; negative results are clipped to zero later.
    X = np.square(Y) - const
    X[X < 0] = 0.0
    return X


def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Seurat‑like highly‑variable‑gene selection based on mean‑dispersion.
    Returns column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # Raw dispersion
    disp = gene_vars / (gene_means + eps)

    # Bin by log‑mean
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

    # Z‑score within each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # Keep top n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
) -> np.ndarray:
    """
    Apply `diff_op` successively `n_iter` times and return the *average*
    of the intermediate states (excluding the initial matrix).  This reduces
    over‑smoothing compared with a single high‑power diffusion.
    """
    if n_iter <= 0:
        return data.copy()

    cur = data.copy()
    acc = np.zeros_like(data)

    for _ in range(n_iter):
        cur = diff_op.dot(cur)      # one diffusion step
        acc += cur

    return acc / n_iter             # average of the t states


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 0.5,
) -> np.ndarray:
    """
    Conditional shrinkage for 0 < x < `thresh`:
        x → x² / (x + β)
    Larger values are left untouched.  Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # Apply quadratic‑over‑linear shrink to the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # Keep the larger positive values unchanged
    out[large_mask] = X[large_mask]

    return out


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: int | None = None,
) -> np.ndarray:
    """
    Low‑rank reconstruction of X using truncated SVD.
    Works on dense matrices; the output has the same shape as X.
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

    # Ensure non‑negativity (tiny negatives can appear because of floating‑point)
    np.maximum(approx, 0, out=approx)
    return approx


def _explained_variance_ratio(
    X: np.ndarray,
    X_approx: np.ndarray,
) -> float:
    """Return the fraction of variance explained by the approximation."""
    total_var = np.var(X, axis=0).sum()
    if total_var == 0:
        return 0.0
    residual = X - X_approx
    residual_var = np.var(residual, axis=0).sum()
    return max(0.0, 1.0 - residual_var / total_var)


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # Graph‑diffusion hyper‑parameters
    knn: int | None = None,
    t: int | None = None,
    n_pca: int | None = None,
    decay: float | None = None,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    # HVG selection
    n_hvg: int | None = None,
    hvg_method: str = "disp",
    # Low‑rank (SVD) hyper‑parameters
    lowrank_k: int | None = None,
    # Weights – these will be renormalised internally
    diffusion_weight: float = 0.85,
    lowrank_weight: float = 0.15,
    # Post‑processing
    blend_alpha: float = 0.9,
    beta_shrink: float = 0.05,
    shrink_thresh: float = 0.5,
    scale_columns: bool = True,
    column_scale_clip: float = 3.0,
    sqrt_const: float = 0.375,  # Anscombe constant
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style
    diffusion pipeline that incorporates multi‑scale diffusion,
    adaptive low‑rank weighting and improved variance‑stabilising
    transforms.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph construction and diffusion parameters.  If ``None`` they are
        set automatically from the data shape.

    n_hvg : int or None
        Number of highly‑variable genes used to build the graph.
        ``None`` → ``min(2000, 0.15·n_genes)``.

    hvg_method : {"disp", "var"}
        HVG selection strategy – mean‑dispersion (default) or plain variance.

    lowrank_k : int or None
        Number of SVD components for the low‑rank reconstruction.
        ``None`` → ``min(100, 0.5·n_hvg)``.

    diffusion_weight, lowrank_weight :
        Relative contributions of diffusion and low‑rank components.
        They are internally normalised so that they sum to 1.

    blend_alpha : float ∈ [0, 1]
        Weight for blending the denoised matrix with the original
        normalised matrix (helps avoid over‑smoothing).

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of very small values.

    scale_columns :
        If True, rescale each gene to preserve its original total count.
        The scaling factor is clipped to ``[1/column_scale_clip,
        column_scale_clip]`` to avoid extreme amplification.

    column_scale_clip : float
        Maximum absolute multiplicative factor applied during column scaling.

    sqrt_const :
        Constant added inside the square‑root VST (Anscombe‑like).  ``0.375``
        works well for Poisson data.

    verbose :
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative float matrix – the denoised “counts”.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks, defaults, RNG
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert sparse input to dense (needed for many downstream ops)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # Derive sensible defaults from the data dimensions
    # --------------------------------------------------------------
    if knn is None:
        # Roughly sqrt(N) neighbours, but at least 5 and at most 100
        knn = int(max(5, min(100, np.sqrt(n_cells) * 2)))
    if knn_max is None:
        knn_max = knn * 3
    if t is None:
        # Small diffusion for very small data, larger for bigger data
        t = max(2, min(6, int(np.log2(n_cells) // 2)))
    if decay is None:
        decay = 0.5
    if n_hvg is None:
        n_hvg = min(2000, int(0.15 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if lowrank_k is None:
        lowrank_k = min(100, int(0.5 * n_hvg))

    # Normalise component weights
    total_w = diffusion_weight + lowrank_weight
    if total_w == 0:
        diffusion_weight = lowrank_weight = 0.0
    else:
        diffusion_weight /= total_w
        lowrank_weight /= total_w

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn, "t:", t,
              "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "lowrank_k:", lowrank_k,
              "diff_weight:", diffusion_weight, "lowrank_weight:", lowrank_weight)

    # --------------------------------------------------------------
    # 1️⃣  Variance‑stabilising (Anscombe) transform
    # --------------------------------------------------------------
    X_sqrt = _anscombe_transform(X_arr, const=sqrt_const)

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in the sqrt‑space (rows sum to 1)
    # --------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )  # X_norm rows sum to 1, libsize_sqrt = original row sums (sqrt‑space)

    # --------------------------------------------------------------
    # 3️⃣  HVG selection on the normalised sqrt‑matrix
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (fast PCA internally)
    # --------------------------------------------------------------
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix (sparse)

    # --------------------------------------------------------------
    # 5️⃣  Multi‑scale diffusion of the full normalised sqrt‑matrix
    # --------------------------------------------------------------
    # Short diffusion
    diff_short = _diffuse_average(X_norm, diff_op, t)
    # Longer diffusion (2×t) – captures larger‑scale structure
    diff_long = _diffuse_average(X_norm, diff_op, t * 2)
    # Average the two scales (weights equal)
    diffused = (diff_short + diff_long) / 2.0

    # --------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # --------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # --------------------------------------------------------------
    # 7️⃣  Adaptive weighting of the low‑rank component
    # --------------------------------------------------------------
    # Compute how much variance the low‑rank part explains and adjust its weight.
    # Clamp to avoid extreme swings.
    var_expl = _explained_variance_ratio(X_norm, lowrank)
    # Scale lowrank_weight towards the observed variance fraction, but keep it
    # within a reasonable interval.
    adj_lowrank_weight = lowrank_weight * (0.5 + 0.5 * var_expl)
    adj_diff_weight = 1.0 - adj_lowrank_weight

    if verbose:
        print("[magic_denoise] low‑rank variance explained:", f"{var_expl:.3f}")
        print("[magic_denoise] adjusted weights → diff:", f"{adj_diff_weight:.3f}",
              "lowrank:", f"{adj_lowrank_weight:.3f}")

    # --------------------------------------------------------------
    # 8️⃣  Combine diffusion and low‑rank components
    # --------------------------------------------------------------
    combined = adj_diff_weight * diffused + adj_lowrank_weight * lowrank

    # --------------------------------------------------------------
    # 9️⃣  Row‑normalise again (required for the inverse VST)
    # --------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # --------------------------------------------------------------
    # 🔟  Optional blending with the *raw* normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Inverse Anscombe transform and restore per‑cell library scaling
    # --------------------------------------------------------------
    # At this point we are still in the sqrt‑space (rows sum to 1).
    # Square and multiply by the original sqrt‑library size per cell.
    denoised = np.square(combined_norm)            # (sqrt‑space)² ≈ counts
    denoised = denoised * libsize_sqrt[:, None]   # broadcast over rows

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # --------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)           # original totals per gene
        den_gene_sum = denoised.sum(axis=0)        # after denoising

        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        # Clip extreme amplification / attenuation
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors   # broadcasting over rows

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Return dense array (same shape as input)
    # --------------------------------------------------------------
    return denoised
