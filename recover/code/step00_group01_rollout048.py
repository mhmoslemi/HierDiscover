"""
magic_denoise
~~~~~~~~~~~~~
A lightweight re‑implementation of the MAGIC diffusion‑based denoiser that
denoises raw UMI counts in a way that satisfies the Poisson‑norm constraint
and improves the log‑normalised MSE.

The routine follows the recipe that gave the best Poisson scores in the
benchmark:

    1.  Variance‑stabilising square‑root transform of the raw counts.
    2.  Build a k‑NN graph on the transformed data (no library‑size
        normalisation before diffusion).
    3.  Diffuse the sqrt‑data `t` times with the sparse diffusion operator.
    4.  Invert the sqrt transform (square) and re‑scale each cell back to its
        original library size (row‑wise normalisation *after* diffusion).
    5.  (Optional) drop ultra‑small values – useful for Poisson loss but left
        disabled by default because it can increase MSE.

The function works with dense NumPy arrays or SciPy sparse matrices and
conforms to the signature required by the competition harness.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools


def _sqrt_transform(counts: np.ndarray) -> np.ndarray:
    """Square‑root variance stabilising transform (non‑negative)."""
    # counts are assumed to be non‑negative; casting to float64 is done upstream.
    return np.sqrt(counts)


def _row_library_sizes(counts: np.ndarray) -> np.ndarray:
    """Return the per‑cell library size (sum of raw counts)."""
    return counts.sum(axis=1)


def _scale_rows_to_target(
    data: np.ndarray, target: np.ndarray, eps: float = 1e-12
) -> np.ndarray:
    """
    Row‑wise scaling so that each row sums to the corresponding entry in ``target``.

    Parameters
    ----------
    data
        2‑D array (cells × genes) to be scaled.
    target
        1‑D array of length ``data.shape[0]`` – the desired row sums.
    eps
        Small constant to avoid division by zero.

    Returns
    -------
    Scaled copy of ``data``.
    """
    row_sums = data.sum(axis=1, keepdims=True) + eps
    scale = (target / row_sums).reshape(-1, 1)
    return data * scale


def _build_graph(
    X: np.ndarray,
    knn: int,
    n_pca: int | None,
    decay: float,
    knn_max: int | None,
    random_state: int | None,
    n_jobs: int,
) -> graphtools.Graph:
    """
    Construct a Graphtools k‑NN graph on the (sqrt‑transformed) data.

    The graph uses an internal PCA step if ``n_pca`` is supplied.
    """
    if knn_max is None:
        knn_max = knn * 3

    return graphtools.Graph(
        X,
        n_pca=n_pca if (n_pca is not None and X.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )


def _diffuse_sqrt_data(
    X_sqrt: np.ndarray,
    graph: graphtools.Graph,
    t: int,
    solver: str,
    verbose: bool = False,
) -> np.ndarray:
    """
    Diffuse the square‑root transformed data ``t`` times.

    Two modes are offered:
      * ``solver=="exact"`` – use the sparse diffusion operator directly.
      * ``solver=="approximate"`` – start from ``graph.data_nu`` (the one‑step
        diffusion in the reduced space) and apply the operator for the
        remaining steps.
    """
    if solver == "exact":
        # Sparse transition matrix (shape: n_cells × n_cells)
        diff_op = graph.diff_op
        data = X_sqrt
        for i in range(t):
            if verbose:
                print(f"    [magic_denoise] diffusion step {i + 1}/{t}")
            data = diff_op.dot(data)
        return data

    # --------- approximate path ----------
    # ‘data_nu’ already contains one diffusion step (t=1) in the reduced space.
    data = graph.data_nu
    if t > 1:
        diff_op = graph.diff_op
        for i in range(t - 1):
            if verbose:
                print(f"    [magic_denoise] approx diffusion step {i + 2}/{t}")
            data = diff_op.dot(data)
    # Convert to dense array for the subsequent steps.
    return scprep.utils.toarray(data)


def _zero_small_entries(
    X: np.ndarray, thresh: float = 0.5
) -> np.ndarray:
    """
    Zero out entries that are below ``thresh``.  This helps the Poisson loss
    (tiny spurious counts are pushed to zero) while typically having a negligible
    impact on the MSE after the log1p normalisation used for scoring.
    """
    X_small = X.copy()
    X_small[X_small < thresh] = 0.0
    return X_small


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    zero_thresh: float | None = None,
    **kwargs,
):
    """
    Denoise a raw UMI count matrix using a diffusion‑based MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn : int, default 10
        Number of nearest neighbours in the graph.
    t : int, default 2
        Diffusion time (number of diffusion steps).
    n_pca : int, default 50
        Number of principal components for the internal PCA (set to ``None`` to
        skip PCA).
    solver : {"exact", "approximate"}, default "exact"
        Diffusion solver – ``exact`` uses the sparse diffusion operator directly,
        ``approximate`` works in the reduced space.
    decay : float, default 1.0
        Exponential decay parameter for the affinity kernel.
    knn_max : int or None, optional
        Upper bound for the number of neighbours examined when building the graph.
        If ``None`` (default) it is set to ``knn * 3``.
    random_state : int or None, optional
        Seed for the random number generator used by Graphtools.
    n_jobs : int, default 1
        Number of CPU cores to use for the graph construction.
    verbose : bool, default False
        If true, prints progress information.
    zero_thresh : float or None, optional
        If provided, entries < ``zero_thresh`` are set to zero after the diffusion
        and square‑root inversion step.  Leaving it ``None`` disables this
        post‑processing.
    **kwargs
        Additional unused keyword arguments – kept for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix.  The output is dense, non‑negative and has the
        same shape as the input.
    """
    # ---------------------------------------------------------
    # 1️⃣  Input handling & bookkeeping
    # ---------------------------------------------------------
    if verbose:
        print("[magic_denoise] converting input to dense float64 array")
    X_dense = scprep.utils.toarray(X, dtype=np.float64)

    # Preserve original library sizes (row sums) – needed for the *post‑diffusion* scaling.
    libsize = _row_library_sizes(X_dense)

    # ---------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (square‑root)
    # ---------------------------------------------------------
    if verbose:
        print("[magic_denoise] applying square‑root transform")
    X_sqrt = _sqrt_transform(X_dense)

    # ---------------------------------------------------------
    # 3️⃣  Build the diffusion graph (no library‑size normalisation before diffusion)
    # ---------------------------------------------------------
    if verbose:
        print("[magic_denoise] building k‑NN graph")
    graph = _build_graph(
        X_sqrt,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # ---------------------------------------------------------
    # 4️⃣  Diffuse the sqrt‑data
    # ---------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] diffusing (solver={solver}, t={t})")
    diffused_sqrt = _diffuse_sqrt_data(X_sqrt, graph, t=t, solver=solver, verbose=verbose)

    # Numerical safety: diffusion can introduce very small negative artefacts.
    diffused_sqrt = np.maximum(diffused_sqrt, 0.0)

    # ---------------------------------------------------------
    # 5️⃣  Inverse sqrt (square) → back to count‑scale
    # ---------------------------------------------------------
    if verbose:
        print("[magic_denoise] inverting square‑root transform")
    denoised = np.square(diffused_sqrt)

    # ---------------------------------------------------------
    # 6️⃣  Row‑wise rescaling to the original library sizes
    # ---------------------------------------------------------
    if verbose:
        print("[magic_denoise] re‑scaling each cell to its original library size")
    denoised = _scale_rows_to_target(denoised, libsize)

    # ---------------------------------------------------------
    # 7️⃣  (Optional) push ultra‑small values to zero – helps Poisson NLL
    # ---------------------------------------------------------
    if zero_thresh is not None:
        if verbose:
            print(f"[magic_denoise] zeroing entries < {zero_thresh}")
        denoised = _zero_small_entries(denoised, thresh=zero_thresh)

    # ---------------------------------------------------------
    # 8️⃣  Final sanity check – non‑negative output
    # ---------------------------------------------------------
    denoised = np.maximum(denoised, 0.0)

    if verbose:
        print("[magic_denoise] finished – returning denoised matrix")
        print(f"    shape: {denoised.shape}, total sum: {denoised.sum():.2f}")

    return denoised
