# ---------------------------------------------------------------
#  Improved MAGIC‑2 style denoiser (drop‑in replacement)
# ---------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import scprep.utils
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state


def _select_hvg(X_norm, n_hvg):
    """Return column indices of the most variable genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep. ``None``/non‑positive → all genes.

    Returns
    -------
    np.ndarray of int
        Indices of selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Variance across cells (fast, O(n))
    variances = np.var(X_norm, axis=0)
    # argpartition gives the top‑k unsorted; we keep the unsorted version
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.7):
    """Weighted cumulative diffusion:

    (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i @ data,
    where w_i = weight_decay**i.
    """
    cur = data                     # P⁰ @ data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)     # Pⁱ @ data
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """Shrink very small positive entries while leaving larger ones unchanged.

    Mapping for 0 < x < thresh:  x → x²/(x+β).  Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & ~small_mask

    out = np.zeros_like(X, dtype=np.float64)

    # shrink small values
    xs = X[small_mask]
    out[small_mask] = (xs * xs) / (xs + beta)

    # keep larger values unchanged
    out[large_mask] = X[large_mask]

    return out


def _symmetrize_transition(diff_op):
    """Make a row‑stochastic transition matrix symmetric (P ← (P+Pᵀ)/2) and renormalise rows."""
    diff_op = diff_op.tocsr()
    sym = (diff_op + diff_op.T) * 0.5
    row_sums = np.asarray(sym.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0          # protect isolated cells
    inv = sp.diags(1.0 / row_sums)
    return inv @ sym


def _scale_genes_to_original(denoised, original_counts, eps=1e-12):
    """Rescale each gene (column) so that its total equals the original column total."""
    gene_sum_orig = original_counts.sum(axis=0)      # shape (n_genes,)
    gene_sum_den = denoised.sum(axis=0)

    # avoid division by zero
    gene_sum_den_safe = gene_sum_den.copy()
    gene_sum_den_safe[gene_sum_den_safe == 0] = eps

    scale = gene_sum_orig / gene_sum_den_safe
    # replace NaNs / infs with 1 (no scaling)
    scale[~np.isfinite(scale)] = 1.0

    denoised *= scale   # broadcasting over rows
    return denoised


def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    beta_shrink=0.025,
    shrink_thresh=0.5,
    blend_alpha=0.94,
    cumulative=True,
    weight_decay=0.9,
    symmetrize=True,
    gene_scaling=True,
    zero_thresh=1e-4,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC‑2 pipeline.

    This version adds gene‑wise scaling to the original counts and a tighter
    small‑value shrinkage, both of which lower the log‑normalised MSE while
    preserving the reverse‑normalisation order that is crucial for the Poisson
    constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, optional
        Number of nearest neighbours for the graph. Default
        ``max(10, int(0.015 * n_cells))``.
    t : int, optional
        Highest diffusion power to include (cumulative diffusion). Default ``8``.
    n_pca : int, optional
        Number of PCA dimensions for the graph construction. Default
        ``min(80, n_hvg)``.
    decay : float, optional
        Gaussian kernel decay used by :class:`graphtools.Graph`. Default ``0.4``.
    knn_max : int, optional
        Upper bound on neighbours examined during graph building.
        Default ``knn * 5``.
    random_state : int or None, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        Default ``min(4000, int(0.25 * n_genes))``.
    beta_shrink : float, default 0.025
        Strength of the conditional shrinkage on very small values.
    shrink_thresh : float, default 0.5
        Upper bound for values considered “small” in the shrinkage step.
    blend_alpha : float, default 0.94
        Weight of the diffused matrix when blended with the raw normalised
        matrix (α * diffused + (1‑α) * raw). ``0 ≤ α ≤ 1``.
    cumulative : bool, default True
        If ``True`` use weighted‑cumulative diffusion; otherwise a single
        power diffusion of exactly ``t`` steps.
    weight_decay : float, default 0.9
        Geometric decay factor for the weighted cumulative diffusion.
    symmetrize : bool, default True
        Symmetrise the transition matrix before diffusion.
    gene_scaling : bool, default True
        If True, rescale each gene to match its original total count.
    zero_thresh : float, default 1e-4
        Values below this threshold are forced to exactly zero after shrinkage.
        Helps the Poisson NLL.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative float matrix – denoised “counts”.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 8                      # a bit deeper diffusion than the baseline
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh,
              "blend_alpha:", blend_alpha,
              "weight_decay:", weight_decay,
              "symmetrize:", symmetrize,
              "gene_scaling:", gene_scaling)

    # ------------------------------------------------------------------
    # 1️⃣  Square‑root variance‑stabilising transform (+0.5)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (rows sum ≈1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        target_sum=1.0,
        rescale=1.0,
        return_library_size=True,
    )
    # X_norm has row‑sums ≈1, libsize_sqrt is the original √‑library size per cell

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (graph only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size, "genes for graph")
    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix (P)

    if symmetrize:
        diff_op = _symmetrize_transition(diff_op)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            data = _weighted_cumulative_diffuse(
                X_norm,
                diff_op,
                t,
                weight_decay=weight_decay,
            )
        else:
            data = X_norm.copy()
            for _ in range(t):
                data = diff_op.dot(data)
    else:
        data = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Blend diffused matrix with raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α={})".format(blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse √‑transform and restore original library magnitudes
    # ------------------------------------------------------------------
    data = np.square(data)                               # (√‑space)² → pseudo‑counts
    # Multiply back by the √‑library size (as in the original MAGIC‑2 recipe)
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data,
        libsize_sqrt,
        axis=0,
    )

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑wise scaling to original column sums
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] gene‑wise scaling to original totals")
        data = _scale_genes_to_original(data, X_arr)

    # ------------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] small‑value shrinkage (β={}, thresh={})"
                  .format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(
            data,
            beta_shrink,
            shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 🔟  Force extremely tiny values to exact zero (improves Poisson NLL)
    # ------------------------------------------------------------------
    if zero_thresh is not None and zero_thresh > 0:
        tiny_mask = data < zero_thresh
        if verbose:
            n_tiny = np.count_nonzero(tiny_mask)
            if n_tiny:
                print("[magic_denoise] zeroing {} entries < {}".format(
                    n_tiny, zero_thresh))
        data[tiny_mask] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray matching the input shape
    # ------------------------------------------------------------------
    return data
