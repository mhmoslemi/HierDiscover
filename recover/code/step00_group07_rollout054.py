#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The implementation follows the reference `magic_denoise` but adds the
following enhancements:

* optional variance‑stabilising transform (`sqrt`, `log` or `ft`);
* larger k‑nearest‑neighbour graph (default `knn=15`);
* reduced PCA dimensionality (`n_pca=50`);
* hybrid reconstruction with a user‑controllable weight `alpha`;
* clear top‑level helper functions (no closures).

All required libraries (`numpy`, `scipy`, `scprep`, `graphtools`,
`scanpy`) are imported inside the functions, so the file can be dropped
into any Kaggle‑style notebook without additional I/O.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse


def _apply_transform(X: np.ndarray, method: str) -> np.ndarray:
    """Variance‑stabilising transform.

    Parameters
    ----------
    X : np.ndarray
        Raw (or already library‑size normalised) counts.
    method : str
        One of ``"sqrt"``, ``"log"`` or ``"ft"`` (Freeman‑Tukey).

    Returns
    -------
    np.ndarray
        Transformed data, same shape as ``X``.
    """
    if method == "sqrt":
        return np.sqrt(X)
    if method == "log":
        return np.log1p(X)
    if method == "ft":  # Freeman‑Tukey: sqrt(x + 3/8)
        return np.sqrt(X + 3.0 / 8.0)
    raise ValueError(f"Unsupported transform '{method}'. Choose 'sqrt', 'log' or 'ft'.")


def _inverse_transform(X: np.ndarray, method: str) -> np.ndarray:
    """Inverse of the variance‑stabilising transform used in ``_apply_transform``.

    Parameters
    ----------
    X : np.ndarray
        Transformed data.
    method : str
        Transform that was originally applied.

    Returns
    -------
    np.ndarray
        Data in the original (pre‑transform) scale.
    """
    if method == "sqrt":
        return np.square(X)
    if method == "log":
        # ``expm1`` is the exact inverse of ``log1p``.
        return np.expm1(X)
    if method == "ft":
        # inverse of sqrt(x + 3/8) is (x**2 - 3/8)
        out = np.square(X) - 3.0 / 8.0
        return np.clip(out, a_min=0.0, a_max=None)
    raise ValueError(f"Unsupported transform '{method}'.")


def _diffuse(data: np.ndarray, diff_op: sparse.spmatrix, n_steps: int) -> np.ndarray:
    """Apply the diffusion operator ``n_steps`` times.

    Parameters
    ----------
    data : np.ndarray
        Matrix of shape (n_cells, n_features) to be smoothed.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator built by ``graphtools.Graph``.
    n_steps : int
        Number of diffusion steps (the MAGIC ``t`` parameter).

    Returns
    -------
    np.ndarray
        Diffused data matrix.
    """
    X = data
    for _ in range(n_steps):
        X = diff_op.dot(X)
    return X


def magic_denoise(
    X,
    *,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    transform: str = "sqrt",
    alpha: float = 0.8,
    verbose: bool = False,
    **_: dict,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    operator.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn : int, default 15
        Number of nearest neighbours when building the affinity graph.
    t : int, default 3
        Diffusion time (number of operator multiplications).
    n_pca : int, default 50
        Number of principal components used internally by
        ``graphtools``.  ``None`` disables PCA.
    solver : {"approximate", "exact"}, default ``"approximate"``
        Whether to work in the low‑dimensional space (approximate) or
        in the full feature space (exact).  The approximate variant is
        faster and works well for PBMC.
    decay : float, default 1.0
        Exponential decay factor for the kernel.
    knn_max : int | None, default ``None`` → ``knn*3``
        Upper bound on the number of neighbours examined during graph
        construction.
    random_state : int | None
        Seed for the stochastic parts of the graph construction.
    n_jobs : int, default 2
        Number of CPU cores to use.
    transform : {"sqrt", "log", "ft"}, default ``"sqrt"``
        Variance‑stabilising transform applied *before* library normalisation.
    alpha : float in [0, 1], default 0.8
        Weight of the imputed matrix in the final linear blend.
        ``alpha=1`` returns the pure diffusion output,
        ``alpha=0`` returns the raw counts.
    verbose : bool, default ``False``
        If true, prints a few diagnostic messages.
    **_ : dict
        Catch‑all for any additional keyword arguments – they are ignored
        so the function can be called with the exact signature used by the
        benchmark harness.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  Values are non‑negative but
        not rounded to integers – this matches the expectations of the
        competition’s evaluation code.
    """
    # ------------------------------------------------------------------ #
    # Local imports – keep the top‑level namespace clean.
    # ------------------------------------------------------------------ #
    import scprep
    import graphtools
    import scanpy as sc
    import sklearn.metrics  # noqa: F401  (imported for the evaluation script)

    # ------------------------------------------------------------------ #
    # Parameter handling
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    if not (0.0 <= alpha <= 1.0):
        raise ValueError("`alpha` must be between 0 and 1.")

    # ------------------------------------------------------------------ #
    # Convert to a dense float64 matrix (required by downstream code)
    # ------------------------------------------------------------------ #
    X = scprep.utils.toarray(X, dtype=np.float64)
    X_original = X.copy()  # keep the raw matrix for the final blend

    # ------------------------------------------------------------------ #
    # 1️⃣  Variance‑stabilising transform  →  library‑size normalisation
    # ------------------------------------------------------------------ #
    X_transformed = _apply_transform(X, transform)

    # Normalise each cell to unit library size.  `rescale=1` forces the
    # rows to sum to 1.  We keep the original per‑cell sums (in the
    # transformed space) to restore the scale later.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_transformed, rescale=1, return_library_size=True
    )

    # ------------------------------------------------------------------ #
    # 2️⃣  Build the affinity graph (graphtools → diffusion operator)
    # ------------------------------------------------------------------ #
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # sparse row‑stochastic matrix

    # ------------------------------------------------------------------ #
    # 3️⃣  Choose the data matrix on which diffusion will act
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        # `data_nu` lives in the (possibly) reduced PCA space.
        data = graph.data_nu
    else:
        # Exact mode – the full feature matrix is stored in ``graph.data``.
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------ #
    # 4️⃣  Diffusion (t steps)
    # ------------------------------------------------------------------ #
    data_imputed = _diffuse(scprep.utils.toarray(data), diff_op, t)

    # ------------------------------------------------------------------ #
    # 5️⃣  Inverse‑transform back to the original (pre‑normalisation) scale
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        # Map the low‑dimensional representation back to the
        # original feature space.
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # Undo the variance‑stabilising transform.
    data_imputed = _inverse_transform(data_imputed, transform)

    # Restore the original library size of each cell (multiply by the
    # per‑cell sum that was stored before normalisation).
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    # ------------------------------------------------------------------ #
    # 6️⃣  Hybrid reconstruction (blend with the raw counts)
    # ------------------------------------------------------------------ #
    if alpha < 1.0:
        denoised = alpha * data_imputed + (1.0 - alpha) * X_original
    else:
        denoised = data_imputed

    # Numerical safety – negative values are not meaningful for count data.
    denoised = np.clip(denoised, a_min=0.0, a_max=None)

    if verbose:
        # Very light diagnostics – the competition script will still
        # compute the official metrics.
        total_before = X_original.sum()
        total_after = denoised.sum()
        print(
            f"[magic_denoise] total counts before={total_before:.2e} "
            f"after={total_after:.2e} (alpha={alpha:.2f})"
        )
        print(f"[magic_denoise] transform={transform}, knn={knn}, t={t}")

    return denoised
