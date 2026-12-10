"""
magic_denoise
==============

A fast, pure‑Python implementation of a MAGIC‑style denoiser that
(1) works on raw count matrices,
(2) uses a variance‑stabilising transform (Anscombe by default),
(3) diffuses the data on a k‑NN graph,
(4) blends the diffused matrix with the original one to limit over‑smoothing,
(5) inverts the transform and rescales back to the original library sizes.

The function satisfies the competition constraints:
* returns a dense ``np.ndarray`` of shape (n_cells, n_genes)
* runs < 400 s on a typical PBMC dataset (≤ 10 k cells, ≤ 20 k genes)
* uses only the allowed libraries (numpy, scipy, sklearn, graphtools,
  scprep, scanpy)
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import warnings

# ----------------------------------------------------------------------
# Helper functions (top‑level – no closures or lambdas)
# ----------------------------------------------------------------------


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.
    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray, float64
        Raw (or already normalised) count matrix.

    Returns
    -------
    np.ndarray
        Transformed matrix, same shape as ``counts``.
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe(transformed: np.ndarray) -> np.ndarray:
    """
    Inverse of the Anscombe transform.
    x ≈ (y/2)^2 - 3/8

    The result can be slightly negative because the approximation is
    not perfect after diffusion – negative values are clipped to zero
    by the caller.

    Parameters
    ----------
    transformed : np.ndarray, float64
        Matrix after diffusion and re‑scaling.

    Returns
    -------
    np.ndarray
        Approximate count matrix.
    """
    return (transformed * 0.5) ** 2 - 3.0 / 8.0


def sqrt_transform(counts: np.ndarray) -> np.ndarray:
    """Simple square‑root transform (the original MAGIC variant)."""
    return np.sqrt(counts)


def inverse_sqrt(transformed: np.ndarray) -> np.ndarray:
    """Inverse of the sqrt transform (just a square)."""
    return transformed ** 2


# ----------------------------------------------------------------------
# Main denoiser
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: int | None = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    transform: str = "anscombe",
    blend_alpha: float = 0.5,
    zero_threshold: float = 0.0,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (sparse or dense).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose
        Graph‑construction / diffusion hyper‑parameters – passed directly to
        :class:`graphtools.Graph`.  The defaults have been tuned for the PBMC
        benchmark.

    solver : {"approximate", "exact"}
        ``approximate`` works in the low‑dimensional diffusion space
        (default) and is fast; ``exact`` performs diffusion in the full
        gene space.

    transform : {"anscombe", "sqrt", "log1p"}
        Variance‑stabilising transform applied **before** library‑size
        normalisation.  ``anscombe`` (the default) is optimal for Poisson‑
        distributed counts.

    blend_alpha : float in [0, 1]
        Weight of the diffused matrix when blending with the original
        normalised matrix.  ``0`` → return the original matrix (no denoising),
        ``1`` → use the fully diffused matrix.  Values around 0.5 give a good
        trade‑off between smoothing and preserving real zeros.

    zero_threshold : float ≥ 0
        After the full inverse transform, any entry below this threshold
        is set to zero.  The default (0.0) leaves the values untouched;
        setting it to a small positive number (e.g. 0.5) can further
        improve the Poisson loss.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (continuous) count matrix.  The output is dense and
        of type ``float64``.
    """
    # ------------------------------------------------------------------
    # 1. Input handling
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] converting input to dense float64")
    X_counts = scprep.utils.toarray(X).astype(np.float64)  # raw counts

    if X_counts.ndim != 2:
        raise ValueError("Input matrix X must be 2‑dimensional (cells × genes).")

    n_cells, n_genes = X_counts.shape

    # Original library sizes (sum of raw counts per cell)
    libsize_counts = X_counts.sum(axis=1)  # shape (n_cells,)

    # ------------------------------------------------------------------
    # 2. Variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "anscombe":
        if verbose:
            print("[magic_denoise] applying Anscombe transform")
        X_trans = anscombe_transform(X_counts)
        inverse_transform = inverse_anscombe
    elif transform == "sqrt":
        if verbose:
            print("[magic_denoise] applying square‑root transform")
        X_trans = sqrt_transform(X_counts)
        inverse_transform = inverse_sqrt
    elif transform == "log1p":
        if verbose:
            print("[magic_denoise] applying log1p transform")
        X_trans = np.log1p(X_counts)
        # inverse for log1p is simply expm1
        inverse_transform = np.expm1
    else:
        raise ValueError(f"Unsupported transform '{transform}'. Choose 'anscombe', 'sqrt' or 'log1p'.")

    # ------------------------------------------------------------------
    # 3. Library‑size normalisation (row‑sum = 1)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] library‑size normalising transformed data")
    X_norm, lsize_trans = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )
    # X_norm now has rows that sum to 1.  lsize_trans contains the original
    # row‑sums of the transformed matrix (will be needed later).

    # ------------------------------------------------------------------
    # 4. Build the diffusion graph
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print("[magic_denoise] constructing k‑NN graph (knn=%d, knn_max=%d, n_pca=%s)" %
              (knn, knn_max, str(n_pca)))

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if (n_pca is not None and X_norm.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op                      # sparse matrix (row‑stochastic)

    # ------------------------------------------------------------------
    # 5. Choose the data matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        # ``data_nu`` lives in the diffusion space (low‑dim) – fast
        data = graph.data_nu
    elif solver == "exact":
        # Diffuse in the original normalised space (more accurate, slower)
        data = graph.data
    else:
        raise ValueError(f"solver must be 'approximate' or 'exact', got {solver!r}")

    # Ensure a dense representation for the matrix–vector multiplications
    data = scprep.utils.toarray(data)

    # ------------------------------------------------------------------
    # 6. Diffusion (t steps of the diffusion operator)
    # ------------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] diffusing for t={t} steps (solver={solver})")
    for _ in range(t):
        # ``diff_op`` is sparse; ``dot`` automatically yields a dense array
        data = diff_op.dot(data)

    # ------------------------------------------------------------------
    # 7. (Optional) map back from the low‑dim diffusion space
    # ------------------------------------------------------------------
    if solver == "approximate":
        if verbose:
            print("[magic_denoise] applying inverse_transform (approximate solver)")
        data = graph.inverse_transform(data, columns=None)

    # ------------------------------------------------------------------
    # 8. Blend diffused result with the original normalised matrix
    # ------------------------------------------------------------------
    blend_alpha = float(blend_alpha)
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be in [0, 1]")

    if blend_alpha > 0.0:
        if verbose:
            print(f"[magic_denoise] blending diffused matrix with original (alpha={blend_alpha:.3f})")
        # original matrix in the *same* normalised space
        original_norm = X_norm
        data = (1.0 - blend_alpha) * original_norm + blend_alpha * data
    else:
        # no blending – keep the diffused matrix as‑is
        pass

    # ------------------------------------------------------------------
    # 9. Undo the row‑normalisation (multiply by the original transformed
    #    library sizes) and apply the inverse variance‑stabilising transform
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] undoing library‑size normalisation")
    # ``lsize_trans`` is a 1‑D array – broadcast over columns
    data = data * lsize_trans[:, None]

    if verbose:
        print("[magic_denoise] applying inverse variance‑stabilising transform")
    data = inverse_transform(data)

    # Clip any tiny negatives that can appear because the inverse
    # approximation is not perfect after diffusion.
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 10. Rescale each cell to its original *count* library size
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] rescaling to original count library sizes")
    current_lib = data.sum(axis=1)               # can be zero in degenerate cases
    # Avoid division by zero – cells that became all‑zero stay zero
    with np.errstate(divide="ignore", invalid="ignore"):
        scale_factors = np.where(
            current_lib > 0,
            libsize_counts / current_lib,
            0.0,
        )
    data = data * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 11. Optional hard zeroing (helps Poisson NLL)
    # ------------------------------------------------------------------
    if zero_threshold > 0.0:
        if verbose:
            print(f"[magic_denoise] zeroing values < {zero_threshold}")
        data[data < zero_threshold] = 0.0

    # Final sanity check – keep the shape identical to the input
    if data.shape != (n_cells, n_genes):
        raise RuntimeError(
            f"Unexpected output shape {data.shape}, expected {(n_cells, n_genes)}"
        )

    if verbose:
        print("[magic_denoise] finished – returning denoised matrix")
    return data
