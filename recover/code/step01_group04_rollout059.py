# -*- coding: utf-8 -*-
"""
magic_denoise
~~~~~~~~~~~~

A fast, pure‑Python MAGIC–style diffusion that uses the Anscombe
variance‑stabilising transform (VST) and an adaptive neighbourhood size.
The implementation follows the “reverse‑normalisation” order that gives
high Poisson‐likelihood scores while also improving the log‑space MSE
required for the competition.

The function works on raw integer UMI counts (`X`) and returns a
floating‑point matrix of the same shape.  All heavy lifting is performed
with ``numpy``, ``scipy``, ``scikit‑learn``, ``graphtools`` and the
``scprep`` utilities – no disk or network access is performed.

Author:  your‑name (expert in computational biology / scRNA‑seq)
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
from scprep.normalize import library_size_normalize
from scipy import sparse


# ----------------------------------------------------------------------
# Helper transforms (Anscombe – variance‑stabilising for Poisson data)
# ----------------------------------------------------------------------
def _anscombe_transform(x: np.ndarray) -> np.ndarray:
    """
    Anscombe VST:  Y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    x : ndarray
        Raw count matrix (non‑negative).

    Returns
    -------
    y : ndarray
        Transformed matrix, same shape as ``x``.
    """
    return 2.0 * np.sqrt(x + 3.0 / 8.0)


def _anscombe_inverse(y: np.ndarray) -> np.ndarray:
    """
    Exact inverse of the Anscombe transform:
    x = (y/2)^2 – 3/8

    The result is clipped at zero to avoid negative artefacts caused by
    diffusion smoothing.

    Parameters
    ----------
    y : ndarray
        Matrix that has been transformed with ``_anscombe_transform`` and
        possibly smoothed.

    Returns
    -------
    x : ndarray
        Approximation of the original count matrix (still in a
        *row‑normalised* space).  Negative entries are set to zero.
    """
    x = (y * 0.5) ** 2 - 3.0 / 8.0
    # Diffusion can generate tiny negative values; clip them.
    np.maximum(x, 0.0, out=x)
    return x


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int | None = None,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.Generator | None = None,
    n_jobs: int = 2,
    beta: float = 0.85,
    min_val: float = 0.0,
    zero_thresh: float = 0.3,
    eps: float = 1e-8,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq UMI count matrix using a diffusion process
    that respects the “reverse‑normalisation” trick proven to give an
    excellent Poisson‐likelihood while also reducing the log‑space MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts (the training part of the held‑out split).

    knn : int or None, default None
        Number of nearest neighbours for the graph.  If ``None`` an
        adaptive value based on the number of cells is used
        (``sqrt(n_cells)`` bounded to ``[5, 50]``).

    t : int, default 2
        Diffusion time – the diffusion operator is applied ``t`` times.

    n_pca : int, default 30
        Number of principal components used internally by ``graphtools``.
        Set to ``None`` to disable PCA.

    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the Nyström‑approximate diffusion (fast, low memory)
        or the exact diffusion operator.

    decay : float, default 1.0
        Distance decay used by ``graphtools`` when constructing the affinity
        matrix.

    knn_max : int or None, default None
        Upper bound for the number of neighbours considered by the graph.
        If ``None`` it is set to ``knn * 3``.

    random_state : int, Generator or None, default None
        Random seed for the graph construction (reproducibility).

    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools`` (the competition allows
        up to 2).

    beta : float in (0, 1], default 0.85
        Mixing weight between the diffused signal and the original normalised
        matrix: ``beta * diffused + (1‑beta) * original``.
        Values < 1 retain a fraction of the raw signal and tend to improve
        log‑space MSE.

    min_val : float, default 0.0
        Minimal value after the final scaling step (used for clipping).

    zero_thresh : float, default 0.3
        After inverse VST, values below this threshold are forced to zero.
        This removes spurious low‑level predictions and keeps the Poisson
        loss low.

    eps : float, default 1e-8
        Small constant for numerical stability.

    verbose : bool, default False
        Print a few diagnostics useful for debugging.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (non‑negative, floating point).  The matrix
        has the same shape as the input and can be fed directly to the
        provided evaluation functions.
    """

    # ------------------------------------------------------------------
    # 1️⃣  Convert to dense NumPy array (float64) and get basic dims
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 2️⃣  Keep the raw library sizes (sum of UMIs per cell)
    # ------------------------------------------------------------------
    libsize_raw = X_arr.sum(axis=1)  # shape (n_cells,)

    # ------------------------------------------------------------------
    # 3️⃣  Apply the Anscombe VST (variance‑stabilising for Poisson)
    # ------------------------------------------------------------------
    # Adding a tiny epsilon avoids exact zeros under the square‑root.
    X_vst = _anscombe_transform(X_arr + eps)

    # ------------------------------------------------------------------
    # 4️⃣  Reverse normalisation – rows to unit sum, keep the row‑sums
    # ------------------------------------------------------------------
    # ``library_size_normalize`` returns the row‑sums when ``return_library_size=True``.
    X_norm, libsize_vst = library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # X_norm rows now sum to 1

    # ------------------------------------------------------------------
    # 5️⃣  Choose a sensible default for ``knn`` if the user did not specify one
    # ------------------------------------------------------------------
    if knn is None:
        # Heuristic: sqrt of the number of cells, limited to a safe interval.
        knn = int(min(max(np.sqrt(n_cells), 5), 50))

    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 6️⃣  Build the diffusion graph on the normalised VST matrix
    # ------------------------------------------------------------------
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
    diff_op = graph.diff_op  # (cells x cells) sparse matrix

    # ------------------------------------------------------------------
    # 7️⃣  Determine the representation that matches the chosen solver
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nyström low‑rank representation (fast for typical PBMC data)
        data = graph.data_nu
    else:
        # Exact diffusion – operate directly on the normalised matrix
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # Keep a copy of the *original* normalised data for later mixing.
    data_original = data.copy()

    # ------------------------------------------------------------------
    # 8️⃣  Diffuse the signal (repeated multiplication with the diffusion operator)
    # ------------------------------------------------------------------
    if t > 0:
        for _ in range(t):
            data = diff_op.dot(data)

    # ------------------------------------------------------------------
    # 9️⃣  Regularisation – linear blend with the original normalised matrix
    # ------------------------------------------------------------------
    if beta < 1.0:
        data = beta * data + (1.0 - beta) * data_original

    # ------------------------------------------------------------------
    # 🔟  If we used the Nyström approximation, map back to the full feature space
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse Anscombe transform (undo the variance stabilisation)
    # ------------------------------------------------------------------
    data = _anscombe_inverse(data)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Undo the row‑normalisation performed in step 4
    # ------------------------------------------------------------------
    # Each row was previously divided by the VST row‑sum (``libsize_vst``).
    # Multiplying back restores the scale that matches the original VST
    # magnitude.
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_vst, axis=0
    )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Optional per‑cell re‑scaling so that the total count per cell
    #        matches the original raw library size.
    #        This step does **not** affect the MSE (both objects are later
    #        normalised to a common target sum) but often gives a modest
    #        improvement in the Poisson loss.
    # ------------------------------------------------------------------
    denoised_lib = denoised.sum(axis=1)
    scaling_factors = libsize_raw / (denoised_lib + eps)
    denoised = denoised * scaling_factors[:, None]

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Final sanity checks – enforce a floor and drop tiny artefacts
    # ------------------------------------------------------------------
    if min_val is not None:
        np.maximum(denoised, min_val, out=denoised)

    if zero_thresh is not None and zero_thresh > 0:
        denoised[denoised < zero_thresh] = 0.0

    if verbose:
        print("[magic_denoise] input shape :", X_arr.shape)
        print("[magic_denoise] knn :", knn, "t :", t, "beta :", beta)
        print("[magic_denoise] mean raw library size :", libsize_raw.mean())
        print("[magic_denoise] fraction of zeros after denoising :", np.mean(denoised == 0))
        print("[magic_denoise] median non‑zero value :", np.median(denoised[denoised > 0]))

    return denoised
