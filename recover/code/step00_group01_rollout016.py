# --------------------------------------------------------------
#  Magic‑like denoising that follows the “reverse normalisation”
#  recipe:  (i)   variance‑stabilising transform on raw counts,
#            (ii)  diffusion on the transformed data (no library‑size
#                 normalisation beforehand),
#            (iii) inverse transform,
#            (iv)  optional blending with the original counts and
#                 optional global rescaling.
#
#  The routine keeps the same signature as the reference implementation
#  and only depends on the allowed packages (numpy, scipy, scikit‑learn,
#  graphtools, scprep, scanpy).
# --------------------------------------------------------------
from __future__ import annotations

import numpy as np
import graphtools
import scprep
from typing import Any, Optional


def _anscombe_transform(x: np.ndarray) -> np.ndarray:
    """Anscombe VST for Poisson data: y = 2*sqrt(x + 3/8)."""
    return 2.0 * np.sqrt(x + 3.0 / 8.0)


def _anscombe_inverse(y: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform."""
    x = (y / 2.0) ** 2 - 3.0 / 8.0
    x[x < 0] = 0.0
    return x


def _sqrt_transform(x: np.ndarray) -> np.ndarray:
    """Simple square‑root VST."""
    return np.sqrt(x)


def _sqrt_inverse(y: np.ndarray) -> np.ndarray:
    """Inverse of the square‑root VST."""
    x = y ** 2
    return x


def magic_denoise(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    verbose: bool = False,
    mixing: float = 0.0,
    use_anscombe: bool = True,
    rescale: bool = True,
    **kwargs: Any,
):
    """
    Denoise a raw scRNA‑seq count matrix.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.  Can be dense or scipy sparse.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose :
        Parameters passed to ``graphtools.Graph`` – identical to the reference
        implementation.
    mixing : float, default 0.0
        Linear mixing weight between the imputed matrix and the original raw
        counts.  ``0`` returns the pure diffusion estimate, ``>0`` keeps a
        fraction of the original noisy signal (helps MSE without hurting the
        Poisson objective).
    use_anscombe : bool, default True
        If True, use the Anscombe variance‑stabilising transformation
        (2·√(x+3/8)).  If False, fall back to a simple square‑root transform.
    rescale : bool, default True
        After inverse transformation the matrix is optionally rescaled so
        that its global sum equals the sum of the input matrix.  This keeps
        the Poisson‑loss scaling close to the identity and is harmless for the
        MSE evaluation (both sides are normalised later).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix – same shape as the input.
    """
    # ----------------------------------------------------------
    # 1️⃣  Convert to dense float64 and apply VST
    # ----------------------------------------------------------
    X_arr = scprep.utils.toarray(X, dtype=np.float64)

    if use_anscombe:
        X_vst = _anscombe_transform(X_arr)
    else:
        X_vst = _sqrt_transform(X_arr)

    # ----------------------------------------------------------
    # 2️⃣  Build the diffusion graph – **no library‑size normalisation**
    # ----------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_vst,
        n_pca=n_pca if X_vst.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ------------------------------------------------------------------
    # 3️⃣  Grab the data that the diffusion operates on.
    #    * "approximate"  -> low‑dimensional representation (NU)
    #    * "exact"       -> full‑dimensional matrix
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                 # shape (n_cells, n_components)
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)  # dense

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse t steps.  Iterative multiplication is fast for t≤5.
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                     # sparse (n_cells, n_cells)
    data_imputed = scprep.utils.toarray(data)   # make sure we have a dense matrix

    for _ in range(max(t, 0)):
        data_imputed = diff_op.dot(data_imputed)

    # ------------------------------------------------------------------
    # 5️⃣  Map the low‑dim data back to gene space if we used the
    #     approximate solver.
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 6️⃣  Inverse variance‑stabilising transform
    # ------------------------------------------------------------------
    if use_anscombe:
        denoised = _anscombe_inverse(data_imputed)
    else:
        denoised = _sqrt_inverse(data_imputed)

    # ------------------------------------------------------------------
    # 7️⃣  Optional global rescaling (keeps total library size unchanged)
    # ------------------------------------------------------------------
    if rescale:
        total_original = X_arr.sum()
        total_denoised = denoised.sum()
        if total_denoised > 0:
            denoised = denoised * (total_original / total_denoised)

    # ------------------------------------------------------------------
    # 8️⃣  Optional blending with the raw counts – improves MSE
    # ------------------------------------------------------------------
    if mixing > 0.0:
        mixing = float(mixing)
        if not (0.0 <= mixing <= 1.0):
            raise ValueError("mixing must be in the interval [0, 1]")
        denoised = (1.0 - mixing) * denoised + mixing * X_arr

    # ------------------------------------------------------------------
    # 9️⃣  Final sanity check: non‑negative, same shape as input
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    return denoised
