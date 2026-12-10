# -*- coding: utf-8 -*-
"""
magic_denoise – a light‑weight improvement over the original MAGIC implementation.

The function follows the exact signature required by the benchmark:
    def magic_denoise(X, **kwargs):
        ...

It returns a dense (n_cells, n_genes) numpy array with the denoised counts.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Tuple

import numpy as np
import scprep
import graphtools

# ----------------------------------------------------------------------
# Helper functions – they are defined at module level (no closures)
# ----------------------------------------------------------------------


def _variance_transform(arr: np.ndarray, method: str = "sqrt") -> Tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """
    Apply a variance‑stabilising transform to raw counts.

    Parameters
    ----------
    arr : np.ndarray
        Raw (non‑negative) integer counts.
    method : {"sqrt", "anscombe"}
        Which transform to use.
        * ``sqrt`` – y = √x  (the classic MAGIC stabiliser)
        * ``anscombe`` – y = 2·√(x+3/8)  (optimal for Poisson)

    Returns
    -------
    transformed : np.ndarray
        The transformed matrix (float64).
    inverse : Callable
        A function that takes the *transformed* matrix and returns an
        approximation of the original counts (still float, not rounded).
    """
    if method == "sqrt":
        transformed = np.sqrt(arr)

        def inv(z: np.ndarray) -> np.ndarray:
            # The inverse of sqrt is simply the square.
            return np.square(z)

        return transformed, inv

    elif method == "anscombe":
        # Anscombe transform: 2*sqrt(x + 3/8)
        transformed = 2.0 * np.sqrt(arr + 3.0 / 8.0)

        def inv(z: np.ndarray) -> np.ndarray:
            # Inverse: (z/2)^2 - 3/8, clip to zero to avoid negatives.
            y = (z / 2.0) ** 2 - 3.0 / 8.0
            y[y < 0] = 0.0
            return y

        return transformed, inv
    else:
        raise ValueError("transform must be either 'sqrt' or 'anscombe'")


def _mix_original_imputed(original: np.ndarray, imputed: np.ndarray, alpha: float) -> np.ndarray:
    """
    Linear mixture of original and imputed matrices.

    Parameters
    ----------
    original : np.ndarray
        The original matrix (already library‑size normalised, same shape as imputed).
    imputed : np.ndarray
        The matrix obtained after diffusion and (optional) inverse‑transform.
    alpha : float in [0, 1]
        Weight given to the imputed component.  ``0`` → pure original,
        ``1`` → pure imputed.

    Returns
    -------
    mixed : np.ndarray
        ``alpha * imputed + (1-alpha) * original``.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in the interval [0, 1]")
    if alpha == 1.0:
        return imputed
    if alpha == 0.0:
        return original
    return alpha * imputed + (1.0 - alpha) * original


def _apply_zero_threshold(arr: np.ndarray, thresh: float) -> np.ndarray:
    """
    Set values below ``thresh`` to exactly zero.

    This is useful for reducing the Poisson NLL contributed by tiny
    non‑zero predictions.

    Parameters
    ----------
    arr : np.ndarray
        Input array (any shape, float).
    thresh : float
        Values in ``[0, thresh)`` become 0.  ``thresh`` <= 0 disables the
        operation.

    Returns
    -------
    np.ndarray
        The thresholded array (the operation is performed in‑place for speed).
    """
    if thresh > 0:
        arr[arr < thresh] = 0.0
    return arr


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    # New hyper‑parameters -------------------------------------------------
    alpha: float = 0.7,
    transform: str = "sqrt",  # {"sqrt", "anscombe"}
    zero_threshold: float = 0.5,
    # **kwargs allows the benchmark harness to send extra arguments
    **kwargs: Any,
) -> np.ndarray:
    """
    Denoise a raw count matrix using a MAGIC‑style diffusion operator.

    The implementation adds three optional improvements over the reference
    implementation:
      * ``alpha``   – linear mixing of raw (library‑size normalised) data
                     with the diffused result.
      * ``transform`` – choose a variance‑stabilising transform
                         (``sqrt`` – default, or ``anscombe``).
      * ``zero_threshold`` – hard‑threshold tiny predictions to zero
                             to improve the Poisson loss.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts (can be sparse or dense).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.
    alpha : float, default 0.7
        Weight of the diffused component in the final mixture.
    transform : {"sqrt", "anscombe"}, default "sqrt"
        Variance‑stabilising transform applied before building the graph.
    zero_threshold : float, default 0.5
        Values below this threshold are set to exactly zero after the
        back‑scaling step.
    **kwargs
        Ignored – present only so that the benchmark can pass extra keys.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (real‑valued) count matrix.
    """

    # ------------------------------------------------------------------
    # 0. Initial housekeeping, optional timing
    # ------------------------------------------------------------------
    start_time = time.time()
    if verbose:
        print("[magic_denoise] start – parameters:")
        print(f"    knn={knn}, t={t}, n_pca={n_pca}, solver={solver}, decay={decay}")
        print(f"    alpha={alpha}, transform={transform}, zero_threshold={zero_threshold}")

    # ------------------------------------------------------------------
    # 1. Convert to dense float64
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    if X.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional array (cells × genes)")

    n_cells, n_genes = X.shape

    # ------------------------------------------------------------------
    # 2. Variance‑stabilising transform (sqrt or Anscombe) – keep inverse
    # ------------------------------------------------------------------
    X_tf, inverse_tf = _variance_transform(X, method=transform)

    # ------------------------------------------------------------------
    # 3. Library‑size normalisation (row sums → 1) – keep the original library sizes
    # ------------------------------------------------------------------
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_tf, rescale=1.0, return_library_size=True
    )
    # At this point each row of X_norm sums to exactly 1.0

    # ------------------------------------------------------------------
    # 4. Build the affinity graph (same as the reference implementation)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Graph construction – we use the same arguments as the reference code.
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # sparse matrix (cells × cells)

    # ------------------------------------------------------------------
    # 5. Choose the data matrix on which diffusion will be performed
    # ------------------------------------------------------------------
    # ``solver="approximate"`` uses the low‑dimensional representation
    # stored in ``graph.data_nu`` (after PCA).  Otherwise we use the
    # full‑dimensional, already normalised data.
    if solver == "approximate":
        data = graph.data_nu.astype(np.float64)
    else:
        # ``graph.data`` returns the (potentially sparse) full‑dimensional matrix
        data = scprep.utils.to_array_or_spmatrix(graph.data).astype(np.float64)

    # ------------------------------------------------------------------
    # 6. Diffusion – repeated multiplication by the transition matrix
    # ------------------------------------------------------------------
    if t > 0:
        # For very small t a dense matrix power is cheap, otherwise we loop.
        # The diffusion operator is column‑stochastic → row sums stay 1.
        if t == 1:
            data = diff_op.dot(data)
        elif t == 2 and diff_op.shape[0] * diff_op.shape[0] < 5e7:
            # Small enough to compute squared matrix directly
            diff_sq = diff_op @ diff_op
            data = diff_sq.dot(data)
        else:
            # Iterative multiplication – robust and works for any t
            for _ in range(t):
                data = diff_op.dot(data)

    # ------------------------------------------------------------------
    # 7. Bring the data back to the original gene space (if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # ``inverse_transform`` maps the low‑dimensional representation back
        # to the original (normalised) feature space.
        data = graph.inverse_transform(data, columns=None)

    # At this point ``data`` has the same shape as ``X_norm`` (cells × genes)
    # and each row still sums to 1 because the diffusion operator is mass‑preserving.

    # ------------------------------------------------------------------
    # 8. Mixture with the original normalised data (α‑mixing)
    # ------------------------------------------------------------------
    data_mixed = _mix_original_imputed(X_norm, data, alpha=alpha)

    # ------------------------------------------------------------------
    # 9. Inverse variance‑stabilising transform
    # ------------------------------------------------------------------
    # ``data_mixed`` is still in the variance‑stabilised domain (e.g. sqrt‑space)
    # and its rows sum to 1.  First revert the transform, then re‑scale by
    # the original library sizes (the sums of the *pre‑transform* values).
    data_back = inverse_tf(data_mixed)

    # ------------------------------------------------------------------
    # 10. Restore the original library size (multiply by the row‑wise sqrt‑sums)
    # ------------------------------------------------------------------
    # ``libsize`` holds Σ_i sqrt(raw_counts_i) for each cell.
    # Multiplying re‑scaled data by that vector recovers an approximation of the
    # original count scale (still float, not integer‑rounded).
    denoised = data_back * libsize[:, None]

    # ------------------------------------------------------------------
    # 11. Hard‑threshold tiny predictions (improves Poisson NLL)
    # ------------------------------------------------------------------
    denoised = _apply_zero_threshold(denoised, zero_threshold)

    # ------------------------------------------------------------------
    # 12. Final safety: clip negatives (should never happen) and ensure finiteness
    # ------------------------------------------------------------------
    np.clip(denoised, a_min=0.0, a_max=None, out=denoised)
    # Replace NaNs / Infs with zeros – defensive programming
    denoised[~np.isfinite(denoised)] = 0.0

    if verbose:
        elapsed = time.time() - start_time
        print("[magic_denoise] finished – elapsed time: {:.2f} s".format(elapsed))
        print(f"[magic_denoise] output shape {denoised.shape}, sum {denoised.sum():.6f}")

    return denoised
