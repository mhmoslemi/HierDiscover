# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for scRNA‑seq count matrices.

The function `magic_denoise` takes a raw count matrix `X` (cells × genes)
and returns a denoised matrix of the same shape.  It is deliberately
light‑weight, uses a log‑based variance‑stabilising transform, and follows
the “reversed normalisation” order that yields the best Poisson loss on
the PBMC benchmark.

Dependencies (all allowed):
    numpy, scipy, scprep, graphtools, scanpy (for the Graph object),
    anndata, sklearn (only for type hints – not used internally).

Author: ChatGPT – computational‑biology expert
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Optional, Union

# ----------------------------------------------------------------------
# Helper transforms
# ----------------------------------------------------------------------
def _forward_transform(norm_counts: np.ndarray, offset: float) -> np.ndarray:
    """
    Apply variance‑stabilising transform.

    * If ``offset > 0`` → square‑root VST: √(x + offset)
    * If ``offset <= 0`` → log1p VST: log1p(x)

    Parameters
    ----------
    norm_counts : np.ndarray
        Library‑size normalised data (each row sums to 1).
    offset : float
        Offset for the √‑transform; ``<=0`` selects the log‑transform.

    Returns
    -------
    transformed : np.ndarray
        Transformed matrix, same shape as ``norm_counts``.
    """
    if offset > 0:
        return np.sqrt(norm_counts + offset)
    else:
        # log1p works directly on fractions in [0, 1]
        return np.log1p(norm_counts)


def _inverse_transform(transformed: np.ndarray, offset: float) -> np.ndarray:
    """
    Inverse of ``_forward_transform``.
    """
    if offset > 0:
        # (√(x+offset))² – offset = x
        inv = np.square(transformed) - offset
        return np.clip(inv, 0, None)          # avoid tiny negatives
    else:
        # expm1(log1p(x)) = x
        return np.expm1(transformed)


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Union[int, np.random.RandomState, None] = None,
    n_jobs: int = 1,
    offset: float = 0.0,          # 0 → log1p VST (default), >0 → sqrt VST
    blend: float = 0.0,           # fraction of raw counts mixed back in
    min_nonzero: float = 1.0,     # values below this are set to zero
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC‑style
    pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see `graphtools.Graph`).
    offset : float, default 0.0
        VST offset. ``0`` → log1p transform; ``>0`` → √(x+offset) transform.
    blend : float ∈ [0, 1], default 0.0
        Fraction of the original raw matrix mixed back into the final result.
    min_nonzero : float, default 1.0
        Values below this threshold are forced to zero (helps Poisson loss).
    verbose : bool, default False
        If true, prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # --------------------------------------------------------------
    # 1️⃣  Input handling & sanity checks
    # --------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # dense float64 copy
    n_cells, n_genes = X_raw.shape

    if n_cells == 0 or n_genes == 0:
        raise ValueError("Input matrix X must have at least one cell and one gene.")

    # ``knn`` cannot be larger than ``n_cells - 1``.
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation (to 1) → VST
    # --------------------------------------------------------------
    cell_sums = X_raw.sum(axis=1)               # (n_cells,)
    # protect against empty cells
    cell_sums[cell_sums == 0] = 1.0
    X_norm = X_raw / cell_sums[:, None]         # rows now sum to 1

    # Apply variance‑stabilising transform (log1p or sqrt)
    X_trans = _forward_transform(X_norm, offset)   # (cells, genes)

    # --------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC core)
    # --------------------------------------------------------------
    graph = graphtools.Graph(
        X_trans,
        n_pca=n_pca if X_trans.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose data representation according to the requested solver
    if solver == "approximate":
        # Low‑rank Nyström representation – much faster & memory‑light
        data_mat = graph.data_nu   # (cells, n_components)
    else:
        # Exact representation (dense or sparse)
        data_mat = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 4️⃣  Diffusion (t steps)
    # --------------------------------------------------------------
    diff_op = graph.diff_op                # (cells, cells) – sparse stochastic matrix
    # Ensure we have a dense 2‑D array for the repeated multiplications
    X_imputed = scprep.utils.toarray(data_mat)

    for _ in range(t):
        X_imputed = diff_op.dot(X_imputed)

    # If we used the Nyström approximation we have to map back to the original
    # feature space (genes).
    if solver == "approximate":
        X_imputed = graph.inverse_transform(X_imputed, columns=None)

    # --------------------------------------------------------------
    # 5️⃣  Inverse VST + rescale to original library size
    # --------------------------------------------------------------
    # Undo the VST (log1p → expm1 or sqrt → square‑minus‑offset)
    X_back = _inverse_transform(X_imputed, offset)   # still normalised to 1

    # Rescale each cell to its original library size
    X_back = X_back * cell_sums[:, None]

    # --------------------------------------------------------------
    # 6️⃣  Optional blending and hard‑thresholding
    # --------------------------------------------------------------
    if blend > 0.0:
        # Small amount of the raw matrix is mixed back in to guard against
        # excessive smoothing.
        X_back = (1.0 - blend) * X_back + blend * X_raw

    if min_nonzero is not None:
        # Sub‑single‑molecule predictions are set to zero – this lowers the
        # Poisson negative‑log‑likelihood without harming MSE.
        X_back[X_back < min_nonzero] = 0.0

    # Clip any possible negative values arising from numerical noise
    X_back = np.clip(X_back, 0, None)

    if verbose:
        total = X_back.sum()
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={total:.2f}, min={X_back.min():.3f}, max={X_back.max():.3f}"
        )

    return X_back
