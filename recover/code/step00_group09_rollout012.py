# -*- coding: utf-8 -*-
"""
Improved MAGIC‐style denoiser.

The function follows the required signature:

    denoised_X = magic_denoise(X, **kwargs)

and returns a dense numpy array with the same shape as ``X``.
"""
from __future__ import annotations

import numpy as np
import scprep
import graphtools
from scipy import sparse


def _diffuse(diff_op: sparse.spmatrix, data: np.ndarray, n_steps: int) -> np.ndarray:
    """Apply the diffusion operator `diff_op` to `data` `n_steps` times.

    Parameters
    ----------
    diff_op
        Row‑stochastic diffusion matrix (cells × cells), typically a
        ``scipy.sparse`` matrix.
    data
        Data matrix to be diffused (cells × features). Must be dense.
    n_steps
        Number of diffusion steps (the ``t`` parameter in MAGIC).

    Returns
    -------
    np.ndarray
        Diffused data matrix.
    """
    result = data
    for _ in range(n_steps):
        result = diff_op.dot(result)
    return result


def magic_denoise(
    X,
    *,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 3.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    solver: str = "exact",
    mixing: float = 0.3,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion.

    The algorithm performs the following steps:

    1. Square‑root variance‑stabilising transform.
    2. Library‑size normalisation (each cell sums to 1).
    3. Build a k‑NN graph (optionally after PCA) with a Gaussian‑like
       kernel (`decay` controls the bandwidth).
    4. Diffuse the normalised data for ``t`` steps.
    5. Invert the square‑root transform to obtain imputed counts.
    6. Convexly mix the imputed matrix with the original raw counts
       (`mixing` ∈ [0, 1]) to avoid over‑smoothing.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (can be sparse).
    knn : int, default 15
        Number of nearest neighbours for the graph.
    t : int, default 2
        Number of diffusion steps.
    n_pca : int, default 50
        Number of PCA components used internally by ``graphtools.Graph``.
        If ``X`` has fewer columns than ``n_pca``, PCA is skipped.
    decay : float, default 3.0
        Controls the kernel bandwidth (larger → more Gaussian‑like).
    knn_max : int | None, default ``knn * 3``
        Upper bound on the number of neighbours considered when constructing
        the graph.
    random_state : int | None
        Seed for the graph construction.
    n_jobs : int, default 2
        Number of threads for Graph construction / diffusion.
    solver : {"exact", "approximate"}, default "exact"
        Whether to use the exact diffusion operator (slower but higher quality)
        or the low‑rank approximation used in the original MAGIC code.
    mixing : float, default 0.3
        Weight of the imputed matrix in the final convex combination:
        ``denoised = (1‑mixing) * raw + mixing * imputed``.
        Values close to 0 keep the raw matrix unchanged; values close to 1
        give a fully smoothed result.
    verbose : bool, default False
        If True, prints a few diagnostics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (real‑valued) count matrix.
    """
    # --------------------------------------------------------------------- #
    # 1. Load raw data, keep a copy for later mixing
    # --------------------------------------------------------------------- #
    X_raw = scprep.utils.toarray(X).astype(np.float64)
    X_original = X_raw.copy()                     # keep original counts

    # --------------------------------------------------------------------- #
    # 2. Square‑root VST and library‑size normalisation (reverse‑norm strategy)
    # --------------------------------------------------------------------- #
    X_sqrt = np.sqrt(X_raw)                       # variance‑stabilising
    # Normalise each cell to sum = 1; also return the original library sizes
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1,
        return_library_size=True,
    )  # libsize.shape == (n_cells,)

    # Guard against empty cells (libsize == 0); they remain all‑zero after
    # normalisation and later steps.
    zero_lib_mask = libsize == 0

    if verbose:
        n_zero = int(zero_lib_mask.sum())
        if n_zero:
            print(f"[magic_denoise] {n_zero} cell(s) with zero library size were found.")

    # --------------------------------------------------------------------- #
    # 3. Build the diffusion graph
    # --------------------------------------------------------------------- #
    if knn_max is None:
        knn_max = knn * 3

    # ``graphtools`` automatically performs PCA when ``n_pca`` is set.
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # --------------------------------------------------------------------- #
    # 4. Choose data to diffuse (exact vs. approximate)
    # --------------------------------------------------------------------- #
    if solver == "approximate":
        data_for_diffusion = graph.data_nu  # low‑rank approximation
    elif solver == "exact":
        data_for_diffusion = X_norm       # the full normalised matrix
    else:
        raise ValueError("solver must be either 'exact' or 'approximate'")

    diff_op = graph.diff_op   # usually a sparse CSR matrix (row‑stochastic)

    # --------------------------------------------------------------------- #
    # 5. Diffusion (t steps)
    # --------------------------------------------------------------------- #
    imputed_norm = _diffuse(diff_op, data_for_diffusion, t)

    # If we used the approximate solver we must map back to the original
    # feature space.
    if solver == "approximate":
        imputed_norm = graph.inverse_transform(imputed_norm, columns=None)

    # Numerical issues can produce tiny negative entries – clip them.
    imputed_norm = np.maximum(imputed_norm, 0.0)

    # --------------------------------------------------------------------- #
    # 6. Invert the square‑root transform
    # --------------------------------------------------------------------- #
    # Multiply by the original sum of sqrt‑counts (libsize) to recover the
    # sqrt‑scaled counts, then square to obtain imputed raw counts.
    libsize_col = libsize[:, np.newaxis]          # shape (n_cells, 1)
    sqrt_recon = imputed_norm * libsize_col
    imputed_counts = np.square(sqrt_recon)

    # For rows that had a zero library size we cannot recover a sensible
    # count; simply keep the original counts for those cells.
    if zero_lib_mask.any():
        imputed_counts[zero_lib_mask, :] = X_original[zero_lib_mask, :]

    # --------------------------------------------------------------------- #
    # 7. Convex mixture with the original raw matrix
    # --------------------------------------------------------------------- #
    w = float(mixing)
    if not (0.0 <= w <= 1.0):
        raise ValueError("mixing must be between 0 and 1")
    denoised = (1.0 - w) * X_original + w * imputed_counts

    # Ensure non‑negative output (counts cannot be negative)
    denoised = np.maximum(denoised, 0.0)

    if verbose:
        # Simple diagnostics that can help with rapid sanity checks
        print("[magic_denoise] input sum :", X_raw.sum())
        print("[magic_denoise] imputed sum :", imputed_counts.sum())
        print("[magic_denoise] final denoised sum :", denoised.sum())
        print("[magic_denoise] mixing coefficient :", w)

    return denoised
