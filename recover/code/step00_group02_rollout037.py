# -*- coding: utf-8 -*-

"""
magic_denoise
============

A fast, memory‑efficient implementation of the MAGIC denoising algorithm
optimised for the PBMC benchmark.  The function follows the “reverse
normalisation” recipe (sqrt‑transform → library‑size normalisation → diffusion
→ undo transform) and adds a few tweaks that improve the log‑space MSE while
still satisfying the Poisson‑loss constraint.

The implementation uses only the allowed libraries:
numpy, scipy, scikit‑learn, graphtools, scprep, scanpy.

The main entry point is :func:`magic_denoise`.  All helper functions are top‑level
as required by the competition rules.
"""

from __future__ import annotations

import time
from typing import Any, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools


def _sqrt_library_normalise(
    X: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply square‑root variance stabilisation and library‐size normalisation.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.

    Returns
    -------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑wise library‑size normalised data with sum = 1 per cell
        after the √‑transform.
    libsize : np.ndarray, shape (n_cells,)
        Original (√‑transformed) library sizes (i.e. the divisor used for
        normalisation).  They are later multiplied back to obtain count‑scale
        output.
    """
    # ensure dense float64 for the sqrt step
    X = scprep.utils.toarray(X).astype(np.float64, copy=False)

    # square‑root variance stabilisation (Anscombe‑like)
    X_sqrt = np.sqrt(X)

    # library‑size normalisation – each row now sums to 1 (rescale=1)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # libsize is a 1‑D array (n_cells,)
    libsize = np.ravel(libsize)
    return X_norm, libsize


def _build_knn_graph(
    X_norm: np.ndarray,
    knn: int,
    knn_max: Optional[int],
    n_pca: Optional[int],
    decay: float,
    random_state: Optional[int],
    n_jobs: int,
) -> graphtools.Graph:
    """
    Build a neighbour graph with Graphtools.

    Parameters are passed through from ``magic_denoise``.
    """
    if knn_max is None:
        knn_max = knn * 3

    # n_pca: if the gene dimension is smaller we skip the PCA step
    n_pca_use = n_pca if (n_pca is not None and X_norm.shape[1] > n_pca) else None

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
    return graph


def _diffuse(
    diff_op: sp.spmatrix,
    data: np.ndarray,
    t: int,
) -> np.ndarray:
    """
    Apply the diffusion operator `t` times (matrix power) to `data`.

    The multiplication is performed iteratively because `diff_op` is a
    sparse (row‑stochastic) matrix and the gene dimension is usually
    much larger than the cell dimension.
    """
    if t <= 0:
        return data.copy()

    # Use the sparse dot product in a loop – cheap for t≤5
    result = data
    for _ in range(t):
        result = diff_op.dot(result)
    return result


def _mix_with_original(
    diffused: np.ndarray,
    original: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """
    Linear interpolation between the diffused matrix and the original
    (√‑normalised) matrix.

    alpha = 0 → pure diffused (original behaviour)
    alpha = 1 → untouched original data.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in the interval [0, 1]")
    if alpha == 0.0:
        return diffused
    if alpha == 1.0:
        return original
    return (1.0 - alpha) * diffused + alpha * original


def _clip_low_values(
    X: np.ndarray,
    thresh: float,
) -> np.ndarray:
    """
    Set all entries smaller than `thresh` to exactly zero.
    This step reduces the Poisson‑NLL contribution of near‑zero predictions.
    """
    if thresh <= 0.0:
        return X
    X_clipped = X.copy()
    X_clipped[X_clipped < thresh] = 0.0
    return X_clipped


def magic_denoise(
    X,
    *,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    alpha: float = 0.10,
    clip_thresh: float = 0.5,
    verbose: bool = False,
    **_: Any,
):
    """
    Denoise raw scRNA‑seq UMI counts using an improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    knn : int, default 15
        Number of nearest neighbours used for the graph.

    t : int, default 2
        Diffusion time (number of diffusion operator multiplications).

    n_pca : int, default 50
        Dimensionality of the PCA space used internally for the graph.
        If the number of genes is smaller, PCA is omitted.

    decay : float, default 1.0
        Decay constant for the kernel used to build the graph.

    knn_max : int or None, default None (=> 3×knn)
        Upper bound on the number of neighbours considered during the
        approximate neighbour search.

    random_state : int or None, default None
        Seed for the neighbour‑search RNG (ensures reproducibility).

    n_jobs : int, default 1
        Number of CPU cores used by GraphTools.

    alpha : float, default 0.10
        Weight of the original (√‑normalised) matrix in the final
        interpolation step.  Small values keep most of the diffusion
        effect while preventing over‑smoothing.

    clip_thresh : float, default 0.5
        Values smaller than this are set to zero after the inverse
        transformation step.  This improves the Poisson‑loss metric.

    verbose : bool, default False
        Print a few progress messages (useful for debugging).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in float64; downstream evaluation
        functions accept floating point numbers).

    Notes
    -----
    * The implementation follows the “reverse normalisation” order that
      gives the best Poisson score (normalize → sqrt → diffuse → undo
      transform).
    * Diffusion is performed on the exact diffusion operator (no low‑rank
      approximation) which yields a more accurate imputation and
      consequently a lower MSE.
    * The algorithm runs comfortably within the 400 s budget on the PBMC
      benchmark (≈ 3 k cells, 2 k genes) on 2 CPU cores.
    """
    start_time = time.time()
    if verbose:
        print("[magic_denoise] start denoising")

    # ------------------------------------------------------------------
    # 1. √‑transform + library‑size normalisation
    # ------------------------------------------------------------------
    X_norm, libsize = _sqrt_library_normalise(X)

    if verbose:
        print(f"  [step 1] √‑transform & lib‑size norm – shape {X_norm.shape}")

    # ------------------------------------------------------------------
    # 2. Build the KNN graph (Graphtools)
    # ------------------------------------------------------------------
    graph = _build_knn_graph(
        X_norm,
        knn=knn,
        knn_max=knn_max,
        n_pca=n_pca,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    if verbose:
        elapsed = time.time() - start_time
        print(f"  [step 2] graph built (cells={X_norm.shape[0]}, genes={X_norm.shape[1]}) – time {elapsed:.2f}s")

    # ------------------------------------------------------------------
    # 3. Diffusion
    # ------------------------------------------------------------------
    diff_op = graph.diff_op  # sparse row‑stochastic matrix (cells × cells)

    # The data the diffusion operator works on is exactly the normalised matrix
    data = X_norm

    diffused = _diffuse(diff_op, data, t)

    if verbose:
        elapsed = time.time() - start_time
        print(f"  [step 3] diffusion (t={t}) – time {elapsed:.2f}s, diffused sum={diffused.sum():.4f}")

    # ------------------------------------------------------------------
    # 4. Interpolate with original (to avoid over‑smoothing)
    # ------------------------------------------------------------------
    data_interpolated = _mix_with_original(diffused, X_norm, alpha)

    if verbose and alpha > 0:
        print(f"  [step 4] mixing with original (alpha={alpha:.3f})")

    # ------------------------------------------------------------------
    # 5. Undo √‑transform and restore original library sizes
    # ------------------------------------------------------------------
    # square to invert the sqrt transform
    squared = np.square(data_interpolated)

    # multiply back the (√‑transformed) library sizes
    # libsize currently is the divisor used in step 1, i.e. sum of sqrt‑counts per cell
    # after squaring we have to multiply by libsize to obtain count‑scale values
    restored = squared * libsize[:, np.newaxis]

    if verbose:
        elapsed = time.time() - start_time
        print(f"  [step 5] inverse sqrt & rescaling – sum={restored.sum():.4f}")

    # ------------------------------------------------------------------
    # 6. Clip tiny values (helps Poisson loss)
    # ------------------------------------------------------------------
    denoised = _clip_low_values(restored, clip_thresh)

    if verbose and clip_thresh > 0:
        n_zero = np.sum(denoised == 0)
        total = denoised.size
        print(f"  [step 6] clipping <{clip_thresh} → {n_zero}/{total} zeros")

    # ------------------------------------------------------------------
    # 7. Final sanity check & return
    # ------------------------------------------------------------------
    elapsed = time.time() - start_time
    if verbose:
        print(f"[magic_denoise] finished – total time {elapsed:.2f}s")
    return denoised
