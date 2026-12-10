# --------------------------------------------------------------
#  Improved MAGIC‑style denoising (PBMC benchmark)
# --------------------------------------------------------------

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Optional, Tuple

# ------------------------------------------------------------------
# Helper functions – all defined at top level (no closures)
# ------------------------------------------------------------------

def _select_hvg_dispersion(
    X: np.ndarray,
    n_hvg: Optional[int] = 3000,
) -> np.ndarray:
    """
    Select highly‑variable genes using a simple dispersion metric.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑space matrix.
    n_hvg : int or None
        Number of genes to keep. If ``None`` or larger than the gene count,
        all genes are returned.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X.shape[1]:
        return np.arange(X.shape[1])

    # dispersion = variance / (mean + eps)
    eps = np.finfo(np.float64).eps
    gene_means = X.mean(axis=0)
    gene_vars = X.var(axis=0)
    dispersion = gene_vars / (gene_means + eps)

    # Pick the largest dispersion values
    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
) -> np.ndarray:
    """
    Repeatedly apply a row‑stochastic diffusion operator.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Matrix to diffuse (rows are cells).
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Diffused data of the same shape as ``data``.
    """
    # Ensure a CSR matrix for fast left‑multiplication
    diff_op = sp.csr_matrix(diff_op)
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _gene_mean_scaling(
    data: np.ndarray,
    reference: np.ndarray,
    clip: Tuple[float, float] = (0.5, 2.0),
    low_thresh: float = 0.01,
) -> np.ndarray:
    """
    Scale each gene so that its column mean matches ``reference``.
    The scaling factor is clipped and genes with a very low reference mean
    are left untouched (to avoid exploding Poisson loss).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Data to be scaled (still in √‑space, rows sum to 1).
    reference : np.ndarray, shape (n_genes,)
        Target column‑wise means (typically the means of the original X_norm).
    clip : tuple(float, float)
        Minimum and maximum allowed scaling factor.
    low_thresh : float
        Genes whose reference mean is below this value are not scaled.

    Returns
    -------
    np.ndarray
        Scaled matrix (still dense).
    """
    eps = np.finfo(np.float64).eps
    cur_means = data.mean(axis=0)
    scale = reference / (cur_means + eps)

    # Do not touch genes that are essentially absent
    scale[reference < low_thresh] = 1.0

    lo, hi = clip
    scale = np.clip(scale, lo, hi)

    return data * scale


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """
    Shrink only very small positive entries (x<thresh) while keeping larger
    values untouched.  The mapping x → x²/(x+β) is applied.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 1.0)

    Returns
    -------
    np.ndarray
        Matrix with the same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    # Identify the entries to shrink
    mask = (X > 0) & (X < thresh)

    # Apply the conditional shrinkage
    out = X.copy()
    out[mask] = (X[mask] ** 2) / (X[mask] + beta)
    return out


# ------------------------------------------------------------------
# Main denoising routine
# ------------------------------------------------------------------

def magic_denoise(
    X,
    *,
    knn: Optional[int] = None,
    t: int = 3,
    n_pca: Optional[int] = 50,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    n_hvg: Optional[int] = 3000,
    beta_shrink: float = 0.07,
    shrink_thresh: float = 0.8,
    alpha: float = 0.7,
    scale_genes: bool = True,
    gene_scale_clip: Tuple[float, float] = (0.5, 2.0),
    gene_low_thresh: float = 0.01,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion.  The implementation follows the “reversed normalisation order”
    that preserves the Poisson statistics required for the Poisson‑NLL
    constraint, while adding several tweaks that improve the log‑normalised
    MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int or None, default = adaptive
        Number of nearest neighbours for graph construction.  If ``None`` an
        adaptive value (≈√#cells, bounded between 10 and 30) is used.

    t : int, default 3
        Diffusion power – the transition matrix is applied ``t`` times.

    n_pca : int or None, default 50
        Number of principal components used when constructing the graph.
        If the number of HVGs is smaller than ``n_pca`` the argument is ignored.

    decay : float, default 1.0
        Decay factor for the Gaussian kernel in graph construction.

    knn_max : int or None, default ``knn*4``
        Upper bound on the neighbours examined during graph building.

    random_state : int or None, optional
        Random seed for reproducibility of the neighbour search.

    n_jobs : int, default 2
        Number of CPU cores used by graphtools.

    n_hvg : int or None, default 3000
        Number of highly‑variable genes used to build the neighbourhood graph.

    beta_shrink : float, default 0.07
        Strength of the conditional shrinkage applied to very small positive
        values after inversion to the count scale.

    shrink_thresh : float, default 0.8
        Upper bound for values that are considered “small’’ and thus subject
        to shrinkage.

    alpha : float, default 0.7
        Weight of the diffused matrix when blending with the original
        (row‑stochastic) normalised data.  ``alpha=0`` returns the raw
        normalised matrix, ``alpha=1`` returns the fully diffused matrix.

    scale_genes : bool, default True
        If True, Z‑score the HVG matrix before graph construction (helps the
        neighbour search).

    gene_scale_clip : tuple(float, float), default (0.5, 2.0)
        Minimum/maximum allowed per‑gene scaling factor in the
        ``_gene_mean_scaling`` step.

    gene_low_thresh : float, default 0.01
        Genes whose original mean (in √‑space) is below this value are left
        unscaled – this prevents the Poisson loss from exploding on many
        zero‑expressed genes.

    verbose : bool, default False
        If True, prints progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks & conversion to dense float array
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X, dtype=np.float64, copy=False)
    if verbose:
        print("[magic_denoise] raw matrix  :", X_arr.shape)

    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣  √‑transform (variance‑stabilising) and library‑size normalisation
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)
    libsize_sqrt = X_sqrt.sum(axis=1, keepdims=True)               # (n_cells, 1)
    # Avoid division by zero for empty cells (unlikely in PBMC)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt                                 # rows sum to 1

    if verbose:
        print("[magic_denoise] after √ + lib‑size norm – mean row sum ≈",
              np.mean(np.sum(X_norm, axis=1)))

    # --------------------------------------------------------------
    # 2️⃣  HVG selection (dispersion‑based) – used only for graph building
    # --------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected HVGs:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 3️⃣  Optional Z‑scoring of the HVG matrix (gene‑wise)
    # --------------------------------------------------------------
    if scale_genes:
        gene_means = X_graph.mean(axis=0, keepdims=True)
        gene_std = X_graph.std(axis=0, keepdims=True)
        gene_std[gene_std == 0] = 1.0
        X_graph = (X_graph - gene_means) / gene_std

    # --------------------------------------------------------------
    # 4️⃣  Adaptive neighbourhood size
    # --------------------------------------------------------------
    if knn is None:
        # √#cells, but keep it in a sensible range
        knn = int(np.clip(np.sqrt(n_cells), 10, 30))
    if knn_max is None:
        knn_max = knn * 4

    if verbose:
        print("[magic_denoise] knn =", knn, "knn_max =", knn_max)

    # --------------------------------------------------------------
    # 5️⃣  Build the k‑NN graph (graphtools does internal PCA if needed)
    # --------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if (X_graph.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic transition matrix (sparse)

    # --------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised matrix (not only the HVGs)
    # --------------------------------------------------------------
    diffused = _diffuse_data(X_norm, diff_op, t)

    # --------------------------------------------------------------
    # 7️⃣  Blend raw and diffused matrices (global α)
    # --------------------------------------------------------------
    alpha = float(np.clip(alpha, 0.0, 1.0))
    data_sqrt = (1.0 - alpha) * X_norm + alpha * diffused

    # --------------------------------------------------------------
    # 8️⃣  Per‑gene mean‑preserving scaling (still in √‑space)
    # --------------------------------------------------------------
    ref_means = X_norm.mean(axis=0)               # original √‑means per gene
    data_sqrt = _gene_mean_scaling(
        data_sqrt,
        reference=ref_means,
        clip=gene_scale_clip,
        low_thresh=gene_low_thresh,
    )

    # Renormalise rows to keep them stochastic (sum = 1)
    row_sums = data_sqrt.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    data_sqrt = data_sqrt / row_sums

    # --------------------------------------------------------------
    # 9️⃣  **Correct** inverse √‑transform: multiply by original √‑library size
    # --------------------------------------------------------------
    #   sqrt_est = p_i * L_i      (p_i = data_sqrt row, L_i = Σ√c_ij)
    #   counts   = (sqrt_est)²   = (p_i * L_i)²
    sqrt_est = data_sqrt * libsize_sqrt          # broadcasting (n_cells, 1)
    data_counts = sqrt_est ** 2

    # --------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small positive entries
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(beta={beta_shrink:.4f}, thresh={shrink_thresh})")
        data_counts = _shrink_small_values_conditional(
            data_counts, beta_shrink, shrink_thresh
        )

    # --------------------------------------------------------------
    # 🔢  Numerical safety – enforce non‑negativity & drop epsilons
    # --------------------------------------------------------------
    np.maximum(data_counts, 0.0, out=data_counts)
    eps = np.finfo(data_counts.dtype).eps
    data_counts[data_counts < eps] = 0.0

    if verbose:
        print("[magic_denoise] finished – output shape:", data_counts.shape)

    # --------------------------------------------------------------
    # 🔚  Return a dense ndarray of the same shape as the input
    # --------------------------------------------------------------
    return data_counts
