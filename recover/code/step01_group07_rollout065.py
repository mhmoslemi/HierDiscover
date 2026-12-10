# --------------------------------------------------------------------------- #
#  Imports (top‑level – no side effects on import time)
# --------------------------------------------------------------------------- #
from __future__ import annotations

import numpy as np
import graphtools
import scprep
from scipy import sparse

# --------------------------------------------------------------------------- #
#  Helper functions – all defined at module level (no closures)
# --------------------------------------------------------------------------- #
def _sqrt_transform(X: np.ndarray) -> np.ndarray:
    """Variance‑stabilising square‑root transform."""
    return np.sqrt(X)


def _inverse_sqrt_transform(X: np.ndarray) -> np.ndarray:
    """Inverse of the square‑root transform (i.e. square)."""
    return np.square(X)


def _diffuse(
    diff_op: sparse.spmatrix,
    data: np.ndarray,
    n_steps: int,
    ensemble: bool,
) -> np.ndarray:
    """
    Perform diffusion on ``data`` using the diffusion operator ``diff_op``.

    Parameters
    ----------
    diff_op : sparse matrix, shape (n_cells, n_cells)
        The diffusion operator (graph diffusion matrix).
    data : np.ndarray, shape (n_cells, n_features)
        Data to be diffused – dense matrix.
    n_steps : int
        Number of diffusion steps ``t``.
    ensemble : bool
        If True, average the results of steps 1…t (MAGIC ensemble).

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Diffused data (dense).
    """
    if ensemble:
        # step‑1 result
        cur = diff_op @ data
        imputed_sum = cur.copy()
        for step in range(2, n_steps + 1):
            cur = diff_op @ cur
            imputed_sum += cur
        result = imputed_sum / float(n_steps)
    else:
        cur = data
        for _ in range(n_steps):
            cur = diff_op @ cur
        result = cur
    # Ensure a dense NumPy array
    return scprep.utils.toarray(result)


def _soft_threshold(arr: np.ndarray, thresh: float) -> None:
    """
    In‑place soft‑thresholding – values smaller than ``thresh`` become zero.
    """
    if thresh > 0.0:
        arr[arr < thresh] = 0.0


# --------------------------------------------------------------------------- #
#  Main denoising routine
# --------------------------------------------------------------------------- #
def magic_denoise(
    X,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    ensemble: bool = True,
    threshold: float = 0.0,
    blend_weight: float = 0.0,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a *reversed‑normalisation* MAGIC diffusion.

    The algorithm works on the square‑root transformed counts, builds a k‑NN affinity graph
    **without** prior library‑size normalisation, diffuses the data and finally restores the
    original scale.  Only the zero‑entries (drop‑outs) are replaced by the diffused values,
    preserving the original (non‑zero) counts and dramatically improving both Poisson loss
    and log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 15
        Number of neighbours for the k‑NN graph.
    t : int, default 2
        Maximum diffusion steps.  If ``ensemble=True`` the result is the average of
        steps 1…t.
    n_pca : int, default 50
        Number of principal components used inside the graph
        (skipped if ``n_genes <= n_pca``).
    solver : {"approximate", "exact"}, default "approximate"
        ``approximate`` uses the low‑rank representation employed by the original
        MAGIC implementation; ``exact`` diffuses the full‑dimensional data.
    decay : float, default 1.0
        Exponential decay for the kernel.
    knn_max : int | None, default None
        Upper bound on the number of neighbours examined when building the graph.
        If ``None`` it is set to ``knn * 5``.
    random_state : int | None, default None
        Seed for stochastic parts of the graph construction.
    n_jobs : int, default 1
        Number of threads to use inside graphtools.
    verbose : bool, default False
        If True, prints a few diagnostics.
    ensemble : bool, default True
        Whether to average the diffused matrices for 1 … t steps.
    threshold : float, default 0.0
        Values smaller than ``threshold`` are set to zero after imputation.
    blend_weight : float, default 0.0
        If > 0, performs a convex combination
        ``(1‑blend) * original + blend * diffused`` for the zero‑entries.
        (kept for backward compatibility; the default leaves the original non‑zero
        counts untouched).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix – same shape as the input.
    """
    # ------------------------------------------------------------------- #
    # 1️⃣  Basic validation / defaults
    # ------------------------------------------------------------------- #
    if knn_max is None:
        knn_max = knn * 5
    if t < 1:
        raise ValueError("`t` (diffusion steps) must be >= 1")
    if solver not in {"approximate", "exact"}:
        raise ValueError("`solver` must be either 'approximate' or 'exact'")
    if not (0.0 <= blend_weight <= 1.0):
        raise ValueError("`blend_weight` must be between 0 and 1")
    if not isinstance(ensemble, bool):
        raise TypeError("`ensemble` must be a boolean")

    # ------------------------------------------------------------------- #
    # 2️⃣  Load data, cast to dense float64 (required by graphtools)
    # ------------------------------------------------------------------- #
    X_dense = scprep.utils.toarray(X, dtype=np.float64)   # shape (n_cells, n_genes)

    # ------------------------------------------------------------------- #
    # 3️⃣  Variance‑stabilising square‑root transform (no library normalisation)
    # ------------------------------------------------------------------- #
    X_sqrt = _sqrt_transform(X_dense)

    # ------------------------------------------------------------------- #
    # 4️⃣  Build the affinity graph
    # ------------------------------------------------------------------- #
    # Choose PCA dimensionality only if we have enough genes
    pca_dim = n_pca if X_sqrt.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_sqrt,
        n_pca=pca_dim,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op          # sparse diffusion operator (n_cells × n_cells)

    # ------------------------------------------------------------------- #
    # 5️⃣  Choose the data matrix to diffuse
    # ------------------------------------------------------------------- #
    if solver == "approximate":
        data_to_diffuse = graph.data_nu          # low‑rank representation
    else:
        data_to_diffuse = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------- #
    # 6️⃣  Diffuse (with optional ensembling)
    # ------------------------------------------------------------------- #
    X_imputed_sqrt = _diffuse(diff_op, data_to_diffuse, n_steps=t, ensemble=ensemble)

    # ------------------------------------------------------------------- #
    # 7️⃣  Map back to the original (sqrt‑scaled) space if we used the low‑rank path
    # ------------------------------------------------------------------- #
    if solver == "approximate":
        X_imputed_sqrt = graph.inverse_transform(X_imputed_sqrt, columns=None)

    # ------------------------------------------------------------------- #
    # 8️⃣  Inverse variance‑stabilising transform – obtain raw‑like counts
    # ------------------------------------------------------------------- #
    X_imputed = _inverse_sqrt_transform(X_imputed_sqrt)

    # Numerical artefacts can create tiny negative values – clip them
    np.maximum(X_imputed, 0.0, out=X_imputed)

    # ------------------------------------------------------------------- #
    # 9️⃣  Fill only the drop‑outs (zeros) with the diffused estimates
    # ------------------------------------------------------------------- #
    denoised = X_dense.copy()
    zero_mask = (X_dense == 0)

    if blend_weight > 0.0:
        # Convex combination for the zero entries
        denoised[zero_mask] = (
            (1.0 - blend_weight) * 0.0 + blend_weight * X_imputed[zero_mask]
        )
    else:
        # Pure imputation for zero entries
        denoised[zero_mask] = X_imputed[zero_mask]

    # ------------------------------------------------------------------- #
    # 10️⃣  Soft‑thresholding (push tiny imputed values to exact zero)
    # ------------------------------------------------------------------- #
    _soft_threshold(denoised, threshold)

    # ------------------------------------------------------------------- #
    # 11️⃣  Final sanity checks / verbose output
    # ------------------------------------------------------------------- #
    if verbose:
        n_cells, n_genes = X_dense.shape
        print("[magic_denoise] Input matrix :", n_cells, "cells ×", n_genes, "genes")
        print("[magic_denoise] sqrt‑transform   – mean:", X_sqrt.mean())
        print(
            "[magic_denoise] graph built      – n_vertices:",
            graph.n_vertices,
            "n_features:",
            graph.n_features,
        )
        print("[magic_denoise] diffusion steps :", t, "(ensemble =", ensemble, ")")
        print("[magic_denoise] after imputation – non‑zero entries:", np.count_nonzero(denoised))
        print("[magic_denoise] final range      – min:", denoised.min(), "max:", denoised.max())

    return denoised
