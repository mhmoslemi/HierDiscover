# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for scRNA‑seq count matrices.

The algorithm follows the reverse‑normalisation workflow that works best for the
Poisson evaluation metric, but replaces the simple sqrt VST with the
Anscombe transform, uses the exact diffusion operator by default and adds a
final per‑cell library‑size re‑scaling step.

Author: <your‑name>
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scprep.normalize as normalize
import scipy.sparse as sp
from typing import Any, Optional


def _anscombe_transform(x: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(x + 3.0 / 8.0)


def _anscombe_inverse(y: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform.

    x ≈ (y/2)^2 - 3/8 (truncated to >= 0)
    """
    x = (y / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(x, 0.0)


def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[Any] = None,
    n_jobs: int = 1,
    beta: float = 0.9,
    min_val: float = 0.0,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq UMI count matrix using a MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, default 20
        Number of nearest neighbours for the affinity graph.
    t : int, default 3
        Diffusion time (number of matrix multiplications with the diffusion operator).
    n_pca : int, default 50
        Number of principal components used internally by ``graphtools``.
        If the data have fewer dimensions, the argument is ignored.
    solver : {"exact", "approximate"}, default "exact"
        Use the exact diffusion operator (`exact`) or the Nyström‑approximate
        operator (`approximate`).  Exact diffusion is more accurate and is fast
        enough for typical PBMC data sets.
    decay : float, default 1.0
        Distance‑decay constant used when building the affinity matrix.
    knn_max : int or None, default None
        Upper bound on the number of neighbours considered during graph
        construction.  If ``None`` it is set to ``knn * 3``.
    random_state : int, Generator or None
        Random seed for the graph construction.
    n_jobs : int, default 1
        Number of parallel threads used by ``graphtools``.
    beta : float in (0, 1], default 0.9
        Linear mixing weight for the diffused signal:
        ``mixed = beta * diffused + (1‑beta) * original``.
    min_val : float, default 0.0
        Minimal value after the final scaling step (used for clipping).
    verbose : bool, default False
        Print a few diagnostics for debugging.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (non‑negative, floating point).  The output has the
        same shape as the input and can be fed directly to the supplied
        evaluation functions.
    """

    # ----------------------------------------------------------------------
    # 1️⃣  Convert input to dense floating point array
    # ----------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    if X_arr.ndim != 2:
        raise ValueError("Input matrix X must be 2‑dimensional (cells × genes).")
    n_cells, n_genes = X_arr.shape

    eps = 1e-12  # small constant to avoid division by zero

    # ----------------------------------------------------------------------
    # 2️⃣  Preserve original library sizes (used later for re‑scaling)
    # ----------------------------------------------------------------------
    libsize_raw = X_arr.sum(axis=1)  # shape (n_cells,)

    # ----------------------------------------------------------------------
    # 3️⃣  Variance‑stabilising transform (Anscombe) + reverse normalisation
    # ----------------------------------------------------------------------
    Y = _anscombe_transform(X_arr)                # shape (n_cells, n_genes)
    Y_norm, libsize_trans = normalize.library_size_normalize(
        Y,
        rescale=1.0,               # rows are scaled to sum = 1
        return_library_size=True,
    )
    # libsize_trans  = original row sums of Y (before normalisation)

    # ----------------------------------------------------------------------
    # 4️⃣  Build the diffusion graph
    # ----------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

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
    diff_op = graph.diff_op  # (cells × cells) sparse row‑stochastic matrix

    # ----------------------------------------------------------------------
    # 5️⃣  Choose the data representation compatible with the chosen solver
    # ----------------------------------------------------------------------
    if solver == "approximate":
        # Nyström low‑rank representation
        data = graph.data_nu
    else:  # "exact"
        # Directly use the normalised matrix (dense)
        data = scprep.utils.toarray(graph.data)

    data_original = data.copy()  # keep for optional mixing later

    # ----------------------------------------------------------------------
    # 6️⃣  Diffuse the signal (t successive multiplications)
    # ----------------------------------------------------------------------
    for _ in range(t):
        data = diff_op.dot(data)

    # ----------------------------------------------------------------------
    # 7️⃣  Optional linear mixing with the original normalised signal
    # ----------------------------------------------------------------------
    if beta < 1.0:
        data = beta * data + (1.0 - beta) * data_original

    # ----------------------------------------------------------------------
    # 8️⃣  Inverse Nyström projection (if necessary)
    # ----------------------------------------------------------------------
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    # ----------------------------------------------------------------------
    # 9️⃣  Undo the reverse normalisation (multiply by the row‑wise scaling factor)
    # ----------------------------------------------------------------------
    Y_denoised = data * libsize_trans[:, None]    # shape (cells, genes)

    # ----------------------------------------------------------------------
    # 🔟  Inverse Anscombe transform back to count space
    # ----------------------------------------------------------------------
    X_denoised = _anscombe_inverse(Y_denoised)

    # ----------------------------------------------------------------------
    # 1️⃣1️⃣  Clip to the requested minimum value
    # ----------------------------------------------------------------------
    np.maximum(X_denoised, min_val, out=X_denoised)

    # ----------------------------------------------------------------------
    # 1️⃣2️⃣  Re‑scale each cell to its original library size.
    #       After the diffusion the total counts per cell can drift slightly.
    # ----------------------------------------------------------------------
    row_sums = X_denoised.sum(axis=1) + eps
    scale_factors = libsize_raw / row_sums
    X_denoised = X_denoised * scale_factors[:, None]

    # ----------------------------------------------------------------------
    # 1️⃣3️⃣  Diagnostics (optional)
    # ----------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] input shape :", X_arr.shape)
        print("  knn =", knn, "t =", t, "n_pca =", n_pca, "solver =", solver)
        print("  original library‑size mean :", libsize_raw.mean())
        print("  denoised library‑size mean :", X_denoised.sum(axis=1).mean())
        print("  non‑zero fraction      :", np.count_nonzero(X_denoised) / X_denoised.size)

    return X_denoised
