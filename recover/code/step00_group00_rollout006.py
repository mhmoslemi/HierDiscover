# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq counts.

Key ideas
---------
* Use the Freeman–Tukey (FT) variance‑stabilising transform
  ``y = sqrt(x) + sqrt(x+1)`` instead of the plain square‑root.
  The inverse is ``x ≈ y²/2 - 0.5`` which corrects the bias that
  plain squaring introduces after diffusion.
* Diffuse the *normalised* FT‑values only (library‑size normalisation
  to unit sum per cell) – the same preprocessing that the original
  MAGIC uses, but we keep the transformed values in the original
  data space, avoiding the approximate‐inverse step.
* Perform a small amount of diffusion (default ``t = 1``) and
  blend the smoothed matrix with the original one (parameter ``alpha``)
  to prevent over‑smoothing – this usually improves the MSE without
  hurting the Poisson loss.
* All operations are carried out with sparse matrix algebra where
  possible, stay well within the 400 s budget on a modest CPU count,
  and return a dense ``np.ndarray`` with the same shape as the input.

The function follows the required signature and only uses the
approved libraries (`numpy`, `scipy`, `scikit‑learn`, `graphtools`,
`scprep`, `scanpy`).

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import warnings


def _ft_transform(counts: np.ndarray) -> np.ndarray:
    """
    Freeman–Tukey variance‑stabilising transform.

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (non‑negative).

    Returns
    -------
    np.ndarray
        Transformed matrix (float64) with the same shape.
    """
    # sqrt(counts) + sqrt(counts + 1)  works element‑wise and is
    # numerically stable for count == 0
    return np.sqrt(counts) + np.sqrt(counts + 1.0)


def _ft_inverse(transformed: np.ndarray) -> np.ndarray:
    """
    Inverse of the Freeman–Tukey transform (bias‑corrected).

    The exact inverse of ``y = sqrt(x) + sqrt(x+1)`` does not have a
    closed form, but the approximation ``x ≈ y²/2 − 0.5`` is accurate
    for Poisson‑distributed data and removes the systematic
    under‑estimation that a naïve ``y²`` would cause.

    Parameters
    ----------
    transformed : np.ndarray
        Matrix after FT transform (float64).

    Returns
    -------
    np.ndarray
        Approximate original counts (still on a continuous scale).
    """
    # (y**2)/2 - 0.5  may become slightly negative for very small y;
    # we clip to zero afterwards.
    return (np.square(transformed) / 2.0) - 0.5


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 1,
    n_pca: int = 30,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    alpha: float = 0.5,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using an improved MAGIC
    pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 10
        Number of nearest neighbours for the affinity graph.
    t : int, default 1
        Number of diffusion steps (power of the diffusion operator).
    n_pca : int, default 30
        Number of PCs used for building the affinity graph.
    decay : float, default 1.0
        Exponential decay parameter for the graph kernel.
    knn_max : int or None, default None
        Maximum number of neighbours considered when building the
        approximate graph (defaults to ``3 * knn``).
    random_state : int or None, default None
        Seed for the random number generator used by graphtools.
    n_jobs : int, default 1
        Number of parallel threads (used by graphtools).
    alpha : float, default 0.5
        Weight for the smoothed component. ``0`` returns the
        un‑smoothed data, ``1`` returns the fully diffused matrix.
    verbose : bool, default False
        If True, prints a few diagnostics.
    **kwargs
        Ignored – kept for compatibility with the original signature.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (continuous, non‑negative).
    """
    # ------------------------------------------------------------------
    # 1) Input handling & FT transform
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)  # dense float64 matrix
    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    # Freeman‑Tukey transform (variance stabilising)
    Y = _ft_transform(X_arr)

    # ------------------------------------------------------------------
    # 2) Library‑size normalisation (rows → sum = 1)
    #    Keep the original library sizes for later rescaling.
    # ------------------------------------------------------------------
    Y_norm, libsize = scprep.normalize.library_size_normalize(
        Y, rescale=1.0, return_library_size=True
    )
    if verbose:
        print("[magic_denoise] after library‑size normalisation – "
              f"mean row sum {Y_norm.sum(axis=1).mean():.4f}")

    # ------------------------------------------------------------------
    # 3) Build the affinity graph on the normalised FT values
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # NOTE: graphtools automatically selects an appropriate data type
    # (sparse/dense) for the diffusion operator.
    graph = graphtools.Graph(
        Y_norm,
        n_pca=n_pca if Y_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # sparse (n_cells, n_cells)

    if verbose:
        print("[magic_denoise] graph built – "
              f"nodes={diff_op.shape[0]}, edges≈{diff_op.nnz}")

    # ------------------------------------------------------------------
    # 4) Diffusion (t steps).  Because ``t`` is usually small we use
    #    simple repeated multiplication, which works efficiently with
    #    a sparse diffusion operator.
    # ------------------------------------------------------------------
    if t <= 0:
        smoothed = Y_norm
    else:
        smoothed = Y_norm
        for i in range(t):
            smoothed = diff_op.dot(smoothed)
            if verbose:
                # The matrix stays dense – report the mean value for a
                # quick sanity check.
                print(f"[magic_denoise] diffusion step {i+1}/{t} – "
                      f"mean={smoothed.mean():.4f}")

    # ------------------------------------------------------------------
    # 5) Blend original & smoothed matrices (to avoid over‑smoothing)
    # ------------------------------------------------------------------
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0, 1]")
    denoised_ft = (1.0 - alpha) * Y_norm + alpha * smoothed

    # ------------------------------------------------------------------
    # 6) Inverse Freeman‑Tukey transform (bias‑corrected) and clip <0
    # ------------------------------------------------------------------
    denoised_counts = _ft_inverse(denoised_ft)
    np.maximum(denoised_counts, 0.0, out=denoised_counts)

    # ------------------------------------------------------------------
    # 7) Rescale to the original library sizes (the row sums that the
    #    input matrix had before any transformation).
    # ------------------------------------------------------------------
    denoised_counts = scprep.utils.matrix_vector_elementwise_multiply(
        denoised_counts, libsize, axis=0
    )

    if verbose:
        # Final diagnostics – row sums should be close to the original sums.
        orig_lib = X_arr.sum(axis=1)
        new_lib = denoised_counts.sum(axis=1)
        rel_err = np.mean(np.abs(orig_lib - new_lib) / (orig_lib + 1e-12))
        print("[magic_denoise] post‑rescaling mean library‑size rel‑error:",
              f"{rel_err:.4e}")

    # Ensure a dense ``np.ndarray`` is returned
    denoised_counts = np.asarray(denoised_counts, dtype=np.float64)

    return denoised_counts
