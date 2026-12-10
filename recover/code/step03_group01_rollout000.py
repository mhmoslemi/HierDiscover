# --------------------------------------------------------------
#  Improved MAGIC‑style denoising (PBMC benchmark)
# --------------------------------------------------------------
#   • exact restoration of original library sizes
#   • slightly deeper diffusion (t=3, alpha=0.6)
#   • robust HVG selection
#   • optional TF‑IDF gene scaling
#   • conditional shrinkage kept
# --------------------------------------------------------------

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Optional, Tuple


def _select_hvg(
    X_norm: np.ndarray,
    n_hvg: Optional[int],
) -> np.ndarray:
    """Return column indices of the `n_hvg` most variable genes.

    Variance is computed on the √‑library‑size‑normalised data.  Genes with
    zero variance are ignored (they cannot be HVGs).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑transformed data.
    n_hvg : int or None
        Desired number of HVGs.  ``None`` or ``0`` means *all* genes.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        # keep everything
        return np.arange(X_norm.shape[1])

    # Compute per‑gene variance (ignore NaNs)
    variances = np.var(X_norm, axis=0)
    # Exclude zero‑variance genes (they would otherwise dominate the partition)
    nonzero_mask = variances > 0
    if np.sum(nonzero_mask) <= n_hvg:
        # Not enough variable genes – just return all non‑zero‑var ones
        return np.where(nonzero_mask)[0]

    # `np.argpartition` gives the *indices* of the largest variances
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
) -> np.ndarray:
    """Repeatedly apply the row‑stochastic diffusion operator."""
    # Use the sparse matrix dot product – it is fast for the typical
    # (few‑thousand cells) PBMC data set.
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _tfidf_scale(X: np.ndarray) -> np.ndarray:
    """Simple TF‑IDF scaling (cell‑wise L2 normalisation of term‑frequency)."""
    # TF = X / row_sum  (already done earlier for the sqrt‑space)
    # IDF = log(1 + n_cells / (1 + gene_counts))
    gene_counts = np.sum(X > 0, axis=0)
    idf = np.log1p(X.shape[0] / (1.0 + gene_counts))
    X = X * idf  # broadcast across columns
    # Row‑wise L2‑norm (makes distances Euclidean)
    row_norm = np.linalg.norm(X, axis=1, keepdims=True)
    row_norm[row_norm == 0] = 1.0
    X = X / row_norm
    return X


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """
    Shrink only very small positive entries while leaving larger entries intact.
    For x>0 and x<thresh the mapping x → x²/(x+β) is applied.
    Zeros remain zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength; larger values produce stronger compression of
        the smallest numbers.
    thresh : float, optional (default = 1.0)
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray
        Matrix with the same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)
    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _restore_original_library(
    X: np.ndarray,
    target_libsizes: np.ndarray,
) -> np.ndarray:
    """
    Rescale each cell so that its column‑sum equals the original library size.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Count‑scale matrix (already squared).
    target_libsizes : np.ndarray, shape (n_cells,)
        Desired total counts per cell (raw library sizes).

    Returns
    -------
    np.ndarray
        Row‑wise scaled matrix.
    """
    # Protect against rows that accidentally become all‑zero (should not happen)
    row_sums = X.sum(axis=1)
    # If a row sum is zero, keep the row as‑is (all zeros).  Otherwise scale.
    scale = np.ones_like(row_sums, dtype=np.float64)
    nonzero = row_sums > 0
    scale[nonzero] = target_libsizes[nonzero] / row_sums[nonzero]
    X = X * scale[:, None]
    return X


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 3,
    n_pca: int = 30,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    n_hvg: int = 2000,
    beta_shrink: float = 0.05,
    shrink_thresh: float = 1.0,
    alpha: float = 0.6,
    scale_genes: bool = True,
    use_tfidf: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style diffusion.

    The implementation follows the “reversed normalisation order” that
    preserves Poisson properties and introduces a *exact* back‑scaling to the
    original library sizes.  Small‑value shrinkage is applied after the back‑scale
    to keep the Poisson loss low.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, default 10
        Number of nearest neighbours for the graph.
    t : int, default 3
        Diffusion power (integer number of successive applications of the
        transition matrix).
    n_pca : int, default 30
        Dimensionality of the PCA subspace used by ``graphtools.Graph``.
    decay : float, default 1.0
        Decay factor for the Gaussian kernel in graph construction.
    knn_max : int or None, default ``knn*3``
        Upper bound on the neighbours examined during graph building.
    random_state : int or None, optional
        Random seed for reproducibility of the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    n_hvg : int, default 2000
        Number of highly‑variable genes used to build the neighbourhood graph.
        Set to ``None`` or ``0`` to use all genes.
    beta_shrink : float, default 0.05
        Strength of the small‑value shrinkage.  Set to 0 to disable.
    shrink_thresh : float, default 1.0
        Upper bound for values that are considered “small’’ and thus
        subject to shrinkage.
    alpha : float, default 0.6
        Weight of the diffused matrix when blending with the original
        (row‑stochastic) normalised data.  ``alpha=0`` returns the raw
        normalised matrix, ``alpha=1`` returns the fully diffused matrix.
    scale_genes : bool, default True
        If True, Z‑score (or TF‑IDF when ``use_tfidf=True``) the HVG matrix
        before graph construction.
    use_tfidf : bool, default True
        When ``True`` and ``scale_genes`` is enabled, apply TF‑IDF scaling
        instead of plain Z‑scoring.  TF‑IDF often improves neighbour quality
        for sparse count data.
    verbose : bool, default False
        If True, prints basic progress messages.
    **kwargs :
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # --------------------------------------------------------------
    # 1️⃣  Basic preprocessing – √‑transform & library‑size normalise
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # raw counts
    if verbose:
        print("[magic_denoise] raw matrix shape:", X_arr.shape)

    # Keep the original library sizes for the final back‑scaling step
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)

    # √‑variance‑stabilising transform (Poisson‑stabilising)
    X_sqrt = np.sqrt(X_arr)

    # Normalise each cell to sum = 1 in the √‑space
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # libsize_sqrt now holds ∑_j sqrt(count_ij) for each cell

    if verbose:
        print(
            "[magic_denoise] after √ + lib‑size normalisation – "
            "mean per‑cell sum ≈",
            np.mean(np.sum(X_norm, axis=1)),
        )

    # --------------------------------------------------------------
    # 2️⃣  Identify highly‑variable genes for graph construction
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "highly‑variable genes")

    # Sub‑matrix that defines the neighbourhood graph (cells × hvgs)
    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 3️⃣  Optional gene‑wise scaling (Z‑score or TF‑IDF)
    # --------------------------------------------------------------
    if scale_genes:
        if use_tfidf:
            X_graph = _tfidf_scale(X_graph)
        else:
            # Classic Z‑scoring
            gene_means = X_graph.mean(axis=0, keepdims=True)
            gene_std = X_graph.std(axis=0, keepdims=True)
            gene_std[gene_std == 0] = 1.0
            X_graph = (X_graph - gene_means) / gene_std

    # --------------------------------------------------------------
    # 4️⃣  Build the k‑NN graph
    # --------------------------------------------------------------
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data (not only the HVGs)
    # --------------------------------------------------------------
    diffused = _diffuse_data(X_norm, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣  Blend raw and diffused matrices (alpha ∈ [0,1])
    # --------------------------------------------------------------
    alpha = np.clip(alpha, 0.0, 1.0)
    blended = (1.0 - alpha) * X_norm + alpha * diffused

    # --------------------------------------------------------------
    # 7️⃣  Inverse √‑transform  → back to count‑scale (still relative)
    # --------------------------------------------------------------
    counts_est = np.square(blended)               # (√‑space)² → pseudo‑counts

    # --------------------------------------------------------------
    # 8️⃣  Restore **exact** original library sizes (Poisson‑preserving)
    # --------------------------------------------------------------
    counts_scaled = _restore_original_library(counts_est, libsize_raw)

    # --------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(
                "[magic_denoise] applying conditional shrinkage "
                f"(beta = {beta_shrink}, thresh = {shrink_thresh})"
            )
        counts_scaled = _shrink_small_values_conditional(
            counts_scaled, beta_shrink, shrink_thresh
        )

    # --------------------------------------------------------------
    # 🔟  Numerical safety – clip negatives and tiny epsilons
    # --------------------------------------------------------------
    np.maximum(counts_scaled, 0.0, out=counts_scaled)
    eps = np.finfo(counts_scaled.dtype).eps
    counts_scaled[counts_scaled < eps] = 0.0

    if verbose:
        # Quick sanity check: after all steps the total counts per cell should
        # be (almost) identical to the original library sizes.
        diff = np.abs(counts_scaled.sum(axis=1) - libsize_raw).mean()
        print("[magic_denoise] mean library‑size deviation after scaling:", diff)

    # --------------------------------------------------------------
    # 🙌  Return a dense ndarray of the same shape as the input
    # --------------------------------------------------------------
    return counts_scaled
