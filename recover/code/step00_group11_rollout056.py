# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for raw scRNA‑seq count matrices.

The function follows:
    1. sqrt‑variance‑stabilising transform
    2. library‑size normalisation (rows sum to 1)
    3. PCA → k‑NN → adaptive exponential kernel → row‑stochastic diffusion matrix
    4. t diffusion steps (sparse matrix multiplications)
    5. (optional) convex combination with the original data (alpha)
    6. square the diffused values and multiply by the original sqrt‑library size
       → final denoised counts (same shape as input)

The implementation respects the “reversed normalisation order” that is
crucial for the Poisson‑loss constraint and typically yields a lower MSE
than the reference code (knn = 5, t = 3).
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, diags
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
import scprep


def _sqrt_transform(X: np.ndarray) -> np.ndarray:
    """Element‑wise square‑root, safe for integer count data."""
    return np.sqrt(X)


def _library_size_normalise(
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Row‑wise library‑size normalisation.

    Returns
    -------
    X_norm : ndarray, shape (n_cells, n_genes)
        Each row sums to 1.
    libsize : ndarray, shape (n_cells,)
        Original per‑cell sum of the input matrix (used for the inverse step).
    """
    libsize = X.sum(axis=1, keepdims=True)          # (n_cells, 1)
    # avoid division by zero – rows that are all zeros stay zero
    safe_libsize = libsize.copy()
    safe_libsize[safe_libsize == 0] = 1.0
    X_norm = X / safe_libsize
    return X_norm, libsize.ravel()


def _pca_reduce(
    X: np.ndarray,
    n_components: int,
    random_state: int | None = None,
) -> np.ndarray:
    """Project ``X`` onto the first ``n_components`` PCs using TruncatedSVD."""
    if n_components <= 0 or n_components >= X.shape[1]:
        # nothing to reduce – just return a copy
        return X.copy()
    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
    )
    return svd.fit_transform(X)


def _build_adjacency(
    X_red: np.ndarray,
    knn: int,
    decay: float = 1.0,
    n_jobs: int = 1,
) -> csr_matrix:
    """
    Build a sparse row‑stochastic adjacency matrix from a low‑dimensional embedding.

    The kernel is :math:`w_{ij}=\\exp\\bigl(-d_{ij}/(\\mathrm{decay}\\cdot\\sigma_i)\\bigr)`
    where ``σ_i`` is the median distance of the k‑nearest neighbours of cell *i*.
    """
    n_cells = X_red.shape[0]
    # The NN search asks for knn+1 because the closest neighbour is the cell itself.
    n_neighbors = min(knn + 1, n_cells)

    nn = NearestNeighbors(
        n_neighbors=n_neighbors,
        algorithm="auto",
        metric="euclidean",
        n_jobs=n_jobs,
    )
    nn.fit(X_red)
    distances, indices = nn.kneighbors(X_red)  # (n_cells, n_neighbors)

    # Drop the self‑neighbour (distance == 0, index == i).
    neigh_dist = distances[:, 1:]  # (n_cells, knn) – may be smaller if n_cells‑1 < knn
    neigh_ind = indices[:, 1:]    # (n_cells, knn)

    # Adaptive bandwidth: median distance of the k neighbours of each cell.
    sigma = np.median(neigh_dist, axis=1)            # (n_cells,)
    # Guard against pathological sigma==0
    sigma[sigma == 0] = np.mean(sigma[sigma > 0]) if np.any(sigma > 0) else 1.0

    # Exponential affinity (vectorised)
    weights = np.exp(-neigh_dist / (decay * sigma[:, None]))

    # Assemble the sparse matrix (knn neighbours + self‑loop)
    row_idx = np.concatenate([np.repeat(np.arange(n_cells), knn), np.arange(n_cells)])
    col_idx = np.concatenate([neigh_ind.ravel(), np.arange(n_cells)])
    data = np.concatenate([weights.ravel(), np.ones(n_cells, dtype=np.float64)])

    W = csr_matrix((data, (row_idx, col_idx)), shape=(n_cells, n_cells))

    # Row‑normalise to obtain a stochastic diffusion operator.
    row_sum = np.asarray(W.sum(axis=1)).ravel()
    # Safe‑guard against zero rows (should not happen because of the self‑loop)
    row_sum[row_sum == 0] = 1.0
    D_inv = diags(1.0 / row_sum)
    T = D_inv @ W
    return T


def _diffuse(
    T: csr_matrix,
    X_norm: np.ndarray,
    t: int,
) -> np.ndarray:
    """
    Perform ``t`` diffusion steps by repeated left‑multiplication with the
    stochastic matrix ``T``.  ``X_norm`` must be a dense array (cells × genes).
    """
    X_cur = X_norm.copy()
    for _ in range(t):
        X_cur = T.dot(X_cur)
    return X_cur


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 30,
    decay: float = 1.0,
    alpha: float = 0.0,
    min_val: float = 0.0,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an improved MAGIC‑style pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 30
        Number of neighbours used to build the diffusion operator.
    t : int, default 3
        Number of diffusion steps (matrix powers). Larger ``t`` → stronger smoothing.
    n_pca : int, default 30
        Dimensionality of the PCA embedding on which the k‑NN graph is built.
    decay : float, default 1.0
        Band‑width multiplier for the exponential kernel.
    alpha : float, default 0.0
        If >0, returns a convex combination
        ``(1‑alpha) * diffused + alpha * original``.
        Small ``alpha`` can protect high‑expressed genes from over‑smoothing.
    min_val : float, default 0.0
        After the inverse VST step values smaller than ``min_val`` are set to zero.
        Setting a small positive threshold (e.g. 0.1) can improve the Poisson loss.
    random_state : int or None
        Seed for the PCA randomiser.
    n_jobs : int, default 2
        Number of parallel threads used by the K‑NN search.
    verbose : bool, default False
        Print a few progress messages.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix; shape identical to the input.
    """
    # ----------------------------------------------------------------------
    # 1️⃣  Input handling & variance‑stabilising transform
    # ----------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] raw matrix shape:", X.shape)

    X_sqrt = _sqrt_transform(X)                     # √counts
    X_norm, libsize = _library_size_normalise(X_sqrt)   # rows sum to 1, keep libsize

    # ----------------------------------------------------------------------
    # 2️⃣  Dimensionality reduction (PCA) for a robust neighbour search
    # ----------------------------------------------------------------------
    if n_pca is None or n_pca <= 0:
        X_red = X_norm.copy()
    else:
        n_components = min(n_pca, X_norm.shape[1])
        X_red = _pca_reduce(X_norm, n_components=n_components, random_state=random_state)

    # ----------------------------------------------------------------------
    # 3️⃣  Build a sparse, row‑stochastic diffusion operator
    # ----------------------------------------------------------------------
    T = _build_adjacency(X_red, knn=knn, decay=decay, n_jobs=n_jobs)

    # ----------------------------------------------------------------------
    # 4️⃣  Diffusion (t steps)
    # ----------------------------------------------------------------------
    X_diffused = _diffuse(T, X_norm, t=t)

    # Optional convex mixing with the original normalised matrix
    if alpha > 0.0:
        X_diffused = (1.0 - alpha) * X_diffused + alpha * X_norm

    # ----------------------------------------------------------------------
    # 5️⃣  Inverse variance‑stabilising transform (√ → counts)
    # ----------------------------------------------------------------------
    # Square first, then re‑scale by the original library size (per cell).
    # This matches the “reversed normalisation” order used in the reference.
    denoised = np.square(X_diffused) * libsize[:, None]

    # ----------------------------------------------------------------------
    # 6️⃣  Post‑processing: optional clipping of tiny values
    # ----------------------------------------------------------------------
    if min_val > 0.0:
        denoised[denoised < min_val] = 0.0

    # Ensure no negative artefacts (should never happen, but be safe)
    denoised = np.maximum(denoised, 0.0)

    if verbose:
        print("[magic_denoise] finished – denoised matrix sum:", denoised.sum())
    return denoised
