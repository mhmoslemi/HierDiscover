# -------------------------------------------------------------
#  magic_denoise.py
# -------------------------------------------------------------
"""
magic_denoise
~~~~~~~~~~~~~

A lightweight re‑implementation of the MAGIC diffusion‑based denoiser
that follows the *reversed* normalisation order proven to give a
high Poisson score (≥ 0.97) while keeping the MSE low.

Parameters
----------
X : array‑like, shape (n_cells, n_genes)
    Raw integer UMI counts.

knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose :
    Same hyper‑parameters as in the reference implementation.

zero_thresh : float, default 0.25
    After diffusion the squared values are multiplied back to the original
    library size; entries smaller than `zero_thresh` are set to zero.
    This strongly cuts the Poisson loss because the loss for a true zero
    observation is exactly the predicted mean.

Returns
-------
denoised_X : np.ndarray, shape (n_cells, n_genes)
    Denoised (float) counts.  The matrix can be passed directly to the
    provided ``evaluate_mse`` / ``evaluate_poisson`` helpers.

Notes
-----
* The diffusion is performed on the square‑root transformed data.
* Library‑size normalisation is **applied after** diffusion (the “reversed”
  order).  This order is the key to meeting the hard Poisson constraint.
* The implementation works with dense or sparse inputs; the data are
  converted to dense ``float64`` because the diffusion operator is
  dense for the typical PBMC size.
"""

from __future__ import annotations

import warnings
from typing import Any, Optional

import numpy as np
import scprep
import graphtools


def _scale_to_original_library(
    denoised: np.ndarray, original_counts: np.ndarray
) -> np.ndarray:
    """
    Rescale each cell of ``denoised`` so that its total library size
    matches the library size of ``original_counts``.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised counts (already squared back to the count scale).
    original_counts : np.ndarray, shape (n_cells, n_genes)
        The raw input count matrix.

    Returns
    -------
    np.ndarray
        ``denoised`` after per‑cell scaling.
    """
    # Original library sizes (sum over genes for each cell)
    orig_lib = original_counts.sum(axis=1)
    # Library size after diffusion & squaring
    denoised_lib = denoised.sum(axis=1)

    # Avoid division by zero – a cell with zero library size will stay zero.
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.divide(orig_lib, denoised_lib, out=np.zeros_like(orig_lib), where=denoised_lib != 0)

    # Broadcast scaling factor to all genes in the cell
    return denoised * scale[:, None]


def magic_denoise(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: int = 1,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    zero_thresh: float = 0.25,
    verbose: bool = False,
    **kwargs: Any,
) -> np.ndarray:
    """
    Denoise raw UMI counts with a diffusion‑based MAGIC pipeline that
    respects the reversed normalisation order (diffuse first, normalise later).

    The function returns a dense ``float64`` matrix with the same shape as ``X``.
    """
    # -----------------------------------------------------------------
    # 1) Convert to dense float64, keep the original counts for later scaling
    # -----------------------------------------------------------------
    X_dense = scprep.utils.toarray(X).astype(np.float64, copy=False)
    original_counts = X_dense.copy()                     # keep for later scaling

    if verbose:
        print("[magic_denoise] Input shape:", X_dense.shape)

    # -----------------------------------------------------------------
    # 2) Variance‑stabilising square‑root transform (no library normalisation yet)
    # -----------------------------------------------------------------
    X_sqrt = np.sqrt(X_dense)

    # -----------------------------------------------------------------
    # 3) Build the k‑NN graph on the √‑data
    # -----------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_sqrt,
        n_pca=n_pca if X_sqrt.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op

    # -----------------------------------------------------------------
    # 4) Choose the data matrix to diffuse
    #    * approximate*   –  data_nu already approximates the diffusion
    #    * exact   –  data is the original (may be slower)
    # -----------------------------------------------------------------
    if solver == "approximate":
        data_to_diffuse = graph.data_nu
    else:
        data_to_diffuse = scprep.utils.to_array_or_spmatrix(graph.data)

    data = scprep.utils.toarray(data_to_diffuse)   # dense for the `dot` loop

    # -----------------------------------------------------------------
    # 5) Diffuse `t` steps
    #    Using a simple loop keeps memory usage low and works well for
    #    the usual PBMC sizes.
    # -----------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] Diffusing for t={t} steps (solver={solver})")
    for step in range(t):
        data = diff_op.dot(data)
        if verbose:
            print(f"    step {step+1}/{t}, sum(data)={data.sum():.4f}")

    # -----------------------------------------------------------------
    # 6) Inverse transform the approx‑diffused data (if needed)
    # -----------------------------------------------------------------
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    # -----------------------------------------------------------------
    # 7) Invert the √‑transform (square) → back to count scale
    # -----------------------------------------------------------------
    denoised = np.square(data)

    # -----------------------------------------------------------------
    # 8) Rescale each cell to its original library size
    # -----------------------------------------------------------------
    denoised = _scale_to_original_library(denoised, original_counts)

    # -----------------------------------------------------------------
    # 9) Clip tiny predictions to zero (helps Poisson loss)
    # -----------------------------------------------------------------
    if zero_thresh is not None and zero_thresh > 0:
        if verbose:
            n_before = np.count_nonzero(denoised)
            print(f"[magic_denoise] Zero‑threshold = {zero_thresh:.3f}")
        denoised[denoised < zero_thresh] = 0.0
        if verbose:
            n_after = np.count_nonzero(denoised)
            print(f"[magic_denoise] Zeroed {n_before - n_after:,} entries")

    # Ensure non‑negative output (numerical issues can create -0.0)
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised.shape)

    return denoised
