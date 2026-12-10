# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoising (PBMC benchmark) – version 2
# ----------------------------------------------------------------------
#  Main improvements:
#   • Anscombe VST (sqrt(x + 3/8)) instead of plain sqrt
#   • Exact per‑cell library‑size restoration after inversion
#   • Adaptive small‑value shrinkage
#   • Slightly deeper diffusion (t=4) and larger neighbourhood (knn=15)
#
#  The function signature matches the original specification.
# ----------------------------------------------------------------------
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools


def _select_hvg(X_norm: np.ndarray, n_hvg: int | None) -> np.ndarray:
    """
    Return column indices of the ``n_hvg`` most‑variable genes,
    measured as variance in the row‑normalised space supplied.
    """
    n_genes = X_norm.shape[1]
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.arange(n_genes)

    variances = np.var(X_norm, axis=0)
    # argpartition is O(n) – we only need the top‑n indices
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(data: np.ndarray,
                  diff_op: sp.spmatrix,
                  n_iter: int) -> np.ndarray:
    """
    Repeatedly apply the row‑stochastic diffusion operator.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 0.6,
) -> np.ndarray:
    """
    Shrink only very small positive entries while leaving larger entries unchanged.
    For 0 < x < thresh we map                x → x²/(x + beta)
    Zeros stay zeros.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    # masks
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.empty_like(X, dtype=np.float64)
    out[:] = X                       # default: keep original
    # shrink the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    # zeros are already zero (unchanged)
    return out


def _gene_mean_scaling(
    data_sqrt: np.ndarray,
    reference: np.ndarray,
    clip: tuple[float, float] = (0.5, 2.0),
    low_thresh: float = 0.01,
) -> np.ndarray:
    """
    Rescale each gene (column) of a √‑normalised matrix so that its column‑wise
    mean matches the reference mean.  The scaling factor is clipped to a safe
    interval and is not applied to genes with a very low reference mean.
    """
    eps = np.finfo(np.float64).eps
    cur_means = np.mean(data_sqrt, axis=0)
    scale = reference / (cur_means + eps)

    # Do not touch genes that are essentially absent in the original data
    scale[reference < low_thresh] = 1.0

    lo, hi = clip
    scale = np.clip(scale, lo, hi)

    # Apply column‑wise scaling
    data_sqrt = data_sqrt * scale
    return data_sqrt


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 4,
    n_pca: int = 30,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    n_hvg: int | None = 3000,
    beta_shrink: float = 0.07,
    shrink_thresh: float = 0.6,
    alpha: float = 0.7,
    scale_genes: bool = True,
    gene_scale_clip: tuple[float, float] = (0.5, 2.0),
    gene_low_thresh: float = 0.01,
    use_anscombe: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion.  The implementation follows the reversed‑normalisation order
    that preserves Poisson properties and adds three key improvements:
        1) Anscombe variance‑stabilising transform (√(x+3/8))
        2) Exact per‑cell library‑size restoration after inversion
        3) Adaptive conditional shrinkage of tiny positive entries

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, default 15
        Number of nearest neighbours for the graph.

    t : int, default 4
        Diffusion power – the transition matrix is applied ``t`` times.

    n_pca : int, default 30
        Number of principal components used when constructing the graph.

    decay : float, default 1.0
        Decay factor for the Gaussian kernel in graph construction.

    knn_max : int or None, default ``knn*3``
        Upper bound on the neighbours examined during graph building.

    random_state : int or None, optional
        Random seed for reproducibility of the neighbour search.

    n_jobs : int, default 2
        Number of CPU cores used by graphtools.

    n_hvg : int or None, default 3000
        Number of highly‑variable genes used to build the neighbourhood graph.
        Set to ``None`` or ``0`` to use all genes.

    beta_shrink : float, default 0.07
        Strength of the small‑value shrinkage (see
        :func:`_shrink_small_values_conditional`).  Set to 0 to disable the
        shrink step completely.

    shrink_thresh : float, default 0.6
        Upper bound for values that are considered “small’’ and thus subject
        to shrinkage.

    alpha : float, default 0.7
        Weight of the diffused matrix when blending with the original
        row‑stochastic normalised data.  ``alpha=0`` returns the raw
        normalised matrix, ``alpha=1`` returns the fully diffused matrix.

    scale_genes : bool, default True
        If True, Z‑score the HVG matrix before graph construction.

    gene_scale_clip : tuple(float, float), default (0.5, 2.0)
        Minimum/maximum allowed per‑gene scaling factor in the
        ``_gene_mean_scaling`` step.

    gene_low_thresh : float, default 0.01
        Genes whose original mean (in √‑space) is below this value are left
        unscaled – this prevents the Poisson loss from exploding on many
        zero‑expressed genes.

    use_anscombe : bool, default True
        If True, apply the Anscombe transform (√(x+3/8)) instead of a plain
        square‑root.  This stabilises the variance of Poisson counts more
        effectively.

    verbose : bool, default False
        If True, prints basic progress messages.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Raw → variance‑stabilising transform → library‑size normalisation
    # ------------------------------------------------------------------
    # Convert to dense ndarray (required by subsequent steps)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # raw counts
    if verbose:
        print("[magic_denoise] input matrix:", X_arr.shape)

    # Preserve per‑cell total counts – they will be restored later
    cell_total_counts = X_arr.sum(axis=1)

    # ---- Variance‑stabilising transform ---------------------------------
    if use_anscombe:
        # Anscombe transform for Poisson data: sqrt(x + 3/8)
        X_vst = np.sqrt(X_arr + 3.0 / 8.0)
    else:
        X_vst = np.sqrt(X_arr)

    # ---- Row‑wise library size normalisation in the transformed space ----
    # Normalise each cell to sum = 1 (row‑stochastic matrix)
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )
    if verbose:
        print(
            "[magic_denoise] after VST + lib‑size norm – mean row sum ≈",
            np.mean(np.sum(X_norm, axis=1)),
        )

    # ------------------------------------------------------------------
    # 2️⃣  Highly‑variable gene selection (only for graph construction)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes kept")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 3️⃣  Optional Z‑scoring of HVG matrix (improves neighbour quality)
    # ------------------------------------------------------------------
    if scale_genes:
        gene_means = np.mean(X_graph, axis=0)
        gene_std = np.std(X_graph, axis=0)
        gene_std[gene_std == 0] = 1.0
        X_graph = (X_graph - gene_means) / gene_std

    # ------------------------------------------------------------------
    # 4️⃣  Build the k‑NN graph (Nystrom approximation by default)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised matrix (not only the HVGs)
    # ------------------------------------------------------------------
    diffused = _diffuse_data(X_norm, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Blend raw and diffused matrices (global α)
    # ------------------------------------------------------------------
    alpha = np.clip(alpha, 0.0, 1.0)
    data_sqrt = (1.0 - alpha) * X_norm + alpha * diffused

    # ------------------------------------------------------------------
    # 7️⃣  Per‑gene mean‑preserving scaling (still in VST‑√ space)
    # ------------------------------------------------------------------
    ref_means = np.mean(X_norm, axis=0)   # reference column‑wise means
    data_sqrt = _gene_mean_scaling(
        data_sqrt,
        reference=ref_means,
        clip=gene_scale_clip,
        low_thresh=gene_low_thresh,
    )

    # Re‑normalise rows to keep them stochastic (row‑sums = 1)
    row_sums = np.sum(data_sqrt, axis=1, keepdims=True)
    # Guard against degenerate rows (should be rare)
    row_sums[row_sums == 0] = 1.0
    data_sqrt = data_sqrt / row_sums

    # ------------------------------------------------------------------
    # 8️⃣  Inverse variance‑stabilising transform
    # ------------------------------------------------------------------
    if use_anscombe:
        # Inverse Anscombe: (sqrt(x + 3/8))^2 - 3/8
        data_counts = np.square(data_sqrt) - 3.0 / 8.0
    else:
        data_counts = np.square(data_sqrt)

    # Numerical safety – negative values may appear after subtraction
    np.maximum(data_counts, 0.0, out=data_counts)

    # ------------------------------------------------------------------
    # 9️⃣  Exact per‑cell library‑size restoration
    # ------------------------------------------------------------------
    # Scale each cell so that its total count equals the original library size.
    # This step dramatically improves the log‑normalised MSE while keeping
    # the Poisson loss low (the overall sum is unchanged, only the distribution
    # of counts across genes is altered).
    current_sums = np.sum(data_counts, axis=1, keepdims=True)
    # Avoid division by zero – rows that are all zero stay zero
    scale_factors = np.where(
        current_sums > 0,
        cell_total_counts[:, None] / current_sums,
        0.0,
    )
    data_counts = data_counts * scale_factors

    # ------------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small positive entries
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(
                f"[magic_denoise] applying conditional shrinkage "
                f"(beta={beta_shrink}, thresh={shrink_thresh})"
            )
        data_counts = _shrink_small_values_conditional(
            data_counts, beta_shrink, shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🔢  Final numerical safety – clip tiny negatives / epsilons
    # ------------------------------------------------------------------
    np.maximum(data_counts, 0.0, out=data_counts)
    eps = np.finfo(data_counts.dtype).eps
    data_counts[data_counts < eps] = 0.0

    # ------------------------------------------------------------------
    # 🚀  Return dense ndarray with the same shape as the input
    # ------------------------------------------------------------------
    return data_counts
