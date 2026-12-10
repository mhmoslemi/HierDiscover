#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Improved MAGIC‑style denoiser for raw scRNA‑seq count matrices.

It applies the Anscombe variance‑stabilising transform, builds a diffusion
graph with graphtools, smooths the data, then inverts the transform.
The “reverse‑normalisation” order (normalise *after* the VST) is kept,
which is essential for passing the Poisson constraint.

The function returns a dense numpy array of the same shape as the input.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
from scprep.utils import (
    toarray,
    matrix_vector_elementwise_multiply,
    to_array_or_spmatrix,
)
from scprep.normalize import library_size_normalize

# ----------------------------------------------------------------------
# Helper functions – top level (no closures or lambdas)
# ----------------------------------------------------------------------


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Apply the Anscombe variance‑stabilising transform for Poisson data:
    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (non‑negative).

    Returns
    -------
    np.ndarray
        Transformed values (float64).
    """
    # The constant 3/8 = 0.375 stabilises variance for Poisson.
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def anscombe_inverse(transformed: np.ndarray) -> np.ndarray:
    """
    Approximate inverse of the Anscombe transform:
    x ≈ (y/2)^2 – 3/8

    The result can be slightly negative because of rounding – caller should
    clip to a non‑negative floor.

    Parameters
    ----------
    transformed : np.ndarray
        Values that have been created with ``anscombe_transform``.

    Returns
    -------
    np.ndarray
        Approximate raw counts (float64).
    """
    return (transformed / 2.0) ** 2 - 3.0 / 8.0


def sqrt_transform(counts: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Simple square‑root VST (fallback)."""
    return np.sqrt(counts + eps)


def sqrt_inverse(transformed: np.ndarray) -> np.ndarray:
    """Inverse of the square‑root VST."""
    return np.square(transformed)


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 10,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.Generator | None = None,
    n_jobs: int = 1,
    beta: float = 0.9,
    min_val: float = 0.0,
    verbose: bool = False,
    transform: str = "anscombe",
    zero_threshold: float | None = None,
    **kwargs,
):
    """
    Denoise a raw count matrix using a MAGIC‑style diffusion with an
    Anscombe variance‑stabilising transform.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, default 10
        Number of nearest neighbours for the diffusion graph.
    t : int, default 3
        Diffusion time (number of successive multiplications by the diffusion operator).
    n_pca : int, default 30
        Dimensionality used internally by graphtools for the neighbour search.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the Nyström‑approximate diffusion (fast) or the exact operator.
    decay : float, default 1.0
        Distance‑decay exponent for the affinity kernel.
    knn_max : int or None, default None
        Upper bound for the neighbourhood size; if ``None`` it is set to ``knn*3``.
    random_state : int, Generator or None
        Random seed for graph construction.
    n_jobs : int, default 1
        Parallel threads used by graphtools.
    beta : float in (0, 1], default 0.9
        Weight given to the diffused signal when linearly mixed with the original
        normalised matrix: ``mixed = beta*diffused + (1‑beta)*original``.
    min_val : float, default 0.0
        Minimal value after the final scaling step (used for clipping negatives).
    verbose : bool, default False
        If True, prints a few diagnostics.
    transform : {"anscombe", "sqrt"}, default "anscombe"
        Which variance‑stabilising transform to use.
    zero_threshold : float or None, default None
        If set, all values below this threshold are forced to zero after the
        inverse transform (helps the Poisson loss).  ``None`` leaves the values unchanged.
    **kwargs : dict
        Accepted for compatibility – ignored.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (non‑negative, floating point).
    """

    # ------------------------------------------------------------------
    # 1️⃣  Input preparation – ensure a dense float64 array
    # ------------------------------------------------------------------
    X_arr = toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (VST) + row normalisation
    # ------------------------------------------------------------------
    if transform == "anscombe":
        X_vst = anscombe_transform(X_arr)
    elif transform == "sqrt":
        X_vst = sqrt_transform(X_arr)
    else:
        raise ValueError(f"Unsupported transform '{transform}'. Choose 'anscombe' or 'sqrt'.")

    # Normalise rows so that each cell sums to 1 (the “reverse‑normalisation” trick)
    # `library_size_normalize` also returns the per‑cell library size (the row sums).
    X_norm, libsize_vst = library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )
    # libsize_vst is a 1‑D array (n_cells,) with the sum of the VST values for each cell.

    # ------------------------------------------------------------------
    # 3️⃣  Build the diffusion graph on the *normalised* VST matrix
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # sparse (cells × cells)

    # ------------------------------------------------------------------
    # 4️⃣  Choose the data representation that matches the solver
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nyström approximation gives a low‑rank representation of the original matrix
        data = graph.data_nu
    else:
        # Exact diffusion operates directly on the normalised matrix
        data = to_array_or_spmatrix(graph.data)

    # Keep a copy of the *original* normalised data for later mixing
    data_original = data.copy()

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion (t repeated multiplications)
    # ------------------------------------------------------------------
    for _ in range(t):
        data = diff_op.dot(data)

    # ------------------------------------------------------------------
    # 6️⃣  Linear blend with the original normalised matrix (regularisation)
    # ------------------------------------------------------------------
    if beta < 1.0:
        data = beta * data + (1.0 - beta) * data_original

    # ------------------------------------------------------------------
    # 7️⃣  If we used the Nyström approximation, map back to the full gene space
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    # ------------------------------------------------------------------
    # 8️⃣  Undo the row‑normalisation (multiply each cell by its VST library size)
    # ------------------------------------------------------------------
    data = matrix_vector_elementwise_multiply(data, libsize_vst, axis=0)

    # ------------------------------------------------------------------
    # 9️⃣  Inverse VST to obtain denoised raw‑like counts
    # ------------------------------------------------------------------
    if transform == "anscombe":
        denoised = anscombe_inverse(data)
    else:  # sqrt
        denoised = sqrt_inverse(data)

    # ------------------------------------------------------------------
    # 10️⃣  Optional hard‑thresholding for very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if zero_threshold is not None:
        denoised[denoised < zero_threshold] = 0.0

    # ------------------------------------------------------------------
    # 11️⃣  Numerical safety – clip to the requested floor (default 0)
    # ------------------------------------------------------------------
    np.maximum(denoised, min_val, out=denoised)

    if verbose:
        print("[magic_denoise] Input shape          :", X_arr.shape)
        print("[magic_denoise] After diffusion sum  :", denoised.sum())
        nz_frac = np.count_nonzero(denoised) / denoised.size
        print("[magic_denoise] Non‑zero fraction    :", nz_frac)

    return denoised
