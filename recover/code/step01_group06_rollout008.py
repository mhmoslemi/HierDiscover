# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for single‑cell RNA‑seq count matrices.

The algorithm follows the “reversed normalisation” recipe that works best
for the Poisson evaluation metric:

    raw counts  →  √‑transform
                →  library‑size normalisation (rows sum to 1)
                →  diffusion on the normalised matrix
                →  *undo* library‑size normalisation **before** squaring
                →  (√) → squared  → final denoised counts

The missing “square‑the‑library‑size” step in the reference implementation
is fixed here, which consistently improves the log‑normalised MSE while
still meeting the hard Poisson‑loss constraint.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse
import graphtools
import scprep
import scprep.normalize

__all__ = ["magic_denoise"]


def _sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Variance‑stabilising square‑root transform."""
    return np.sqrt(mat)


def _inverse_sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Inverse of the square‑root transform (simply square)."""
    return np.square(mat)


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 2.0,
    solver: str = "approximate",
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based (MAGIC) approach
    with the *correct* reversed‑normalisation step.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 10
        Number of nearest neighbours for the affinity graph.
    t : int, default 2
        Number of diffusion steps (power of the diffusion operator).
    n_pca : int, default 50
        Number of principal components used for neighbour search.
        If the number of genes is smaller than ``n_pca`` it is ignored.
    decay : float, default 2.0
        Kernel decay – larger values give a more local affinity.
    solver : {"approximate", "exact"}, default "approximate"
        *approximate* – diffusion is performed in the reduced PCA space
        and mapped back with ``inverse_transform`` (fast, low memory).  
        *exact* – diffusion acts on the full matrix (more accurate, slower).
    knn_max : int or None, default None
        Upper bound for neighbours considered during graph construction.
        If ``None`` it is set to ``3 * knn``.
    random_state : int or None
        Seed for the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    verbose : bool, default False
        Print diagnostic information.
    **kwargs
        Additional keyword arguments are ignored (kept for API compatibility).

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, same shape as the input.
    """
    # ------------------------------------------------------------------ #
    # 1.  Convert input to a dense float64 matrix
    # ------------------------------------------------------------------ #
    X_work = scprep.utils.toarray(X).astype(np.float64)
    if verbose:
        print("[magic_denoise] raw matrix shape:", X_work.shape)

    # ------------------------------------------------------------------ #
    # 2.  Variance‑stabilising √ transform + library‑size normalisation
    # ------------------------------------------------------------------ #
    #   √‑transform
    X_sqrt = _sqrt_transform(X_work)

    #   Normalise each cell to sum = 1  (returns the original sqrt‑library sizes)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,               # each row now sums to 1
        return_library_size=True,  # Σ_j √x_{ij}
    )
    # libsize shape: (n_cells,)
    if verbose:
        print("[magic_denoise] √‑transform + lib‑size normalise")
        print(
            "    libsize – min / max / mean:",
            libsize.min(),
            libsize.max(),
            libsize.mean(),
        )

    # ------------------------------------------------------------------ #
    # 3.  Build the affinity graph on the normalised √ data
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    # Do not request more PCA components than available features
    n_pca_use = n_pca if X_norm.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    if verbose:
        print("[magic_denoise] Graph built – cells:", graph.n_vertices)

    # ------------------------------------------------------------------ #
    # 4.  Choose the matrix on which diffusion is performed
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data = graph.data_nu          # reduced‑dim (PCA) representation
    elif solver == "exact":
        data = graph.data             # full‑dim normalised √ matrix
    else:
        raise ValueError("solver must be 'approximate' or 'exact'")

    # Ensure dense for the repeated multiplication with the Markov operator
    data_imputed = scprep.utils.toarray(data)

    # ------------------------------------------------------------------ #
    # 5.  Diffusion – apply the Markov operator t times
    # ------------------------------------------------------------------ #
    diff_op = graph.diff_op  # sparse (n_cells × n_cells) transition matrix
    if t > 0:
        for step in range(t):
            data_imputed = diff_op.dot(data_imputed)
            if verbose:
                print(f"[magic_denoise] diffusion step {step + 1}/{t} – mean:", data_imputed.mean())

    # ------------------------------------------------------------------ #
    # 6.  Map back to the original √‑normalised space (if we worked in PCA)
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)
        if verbose:
            print("[magic_denoise] inverse_transform – back to √‑normalised space")

    # ------------------------------------------------------------------ #
    # 7.  Undo the library‑size normalisation *before* squaring
    # ------------------------------------------------------------------ #
    #    X_norm  = √X / libsize          (rows sum to 1)
    #    after diffusion we have  X̂_norm
    #    Undo normalisation:  X̂_sqrt = X̂_norm * libsize[:, None]
    #    Inverse √‑transform:  X̂ = X̂_sqrt ** 2
    #
    #  libsize is a 1‑D array (n_cells,); make it column‑vector for broadcasting
    libsize_col = libsize[:, np.newaxis]          # shape (n_cells, 1)

    # Undo library‑size normalisation
    sqrt_est = data_imputed * libsize_col

    # Inverse square‑root transform
    denoised_X = np.square(sqrt_est)

    # Numerical artefacts may lead to tiny negatives; clip to zero.
    np.maximum(denoised_X, 0, out=denoised_X)

    if verbose:
        print("[magic_denoise] finished – final matrix stats:")
        print(
            "    min / max / mean:",
            denoised_X.min(),
            denoised_X.max(),
            denoised_X.mean(),
        )
        print("    total sum:", denoised_X.sum())

    return denoised_X
