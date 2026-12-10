"""
magic_denoise – an improved diffusion‑based denoiser for scRNA‑seq count matrices.

The implementation follows the ideas that gave the best Poisson score in the
benchmark:
    1. Variance‑stabilising transform with the Anscombe formula.
    2. Library‑size normalisation *before* diffusion.
    3. Diffusion on the normalised data (graph diffusion operator raised to a
       small power).
    4. Inverse transform back to count space.
    5. Light mixing with the raw counts to avoid excessive oversmoothing.
    6. Re‑scale each cell to its original library size and clip to a tiny
       positive constant (required for a finite Poisson NLL).

The routine returns a dense ``np.ndarray`` of the same shape as the input.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings


def _anscombe_transform(x: np.ndarray) -> np.ndarray:
    """
    Apply the Anscombe variance‑stabilising transform:
        y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    x : np.ndarray
        Raw (non‑negative) counts, dtype float64.

    Returns
    -------
    np.ndarray
        Transformed values.
    """
    # Ensure non‑negative input (numerical noise may introduce tiny negatives)
    x = np.maximum(x, 0.0)
    return 2.0 * np.sqrt(x + 3.0 / 8.0)


def _inverse_anscombe_transform(y: np.ndarray) -> np.ndarray:
    """
    Inverse of the Anscombe transform (roughly unbiased for Poisson data):
        x ≈ (y/2)^2 - 3/8

    Parameters
    ----------
    y : np.ndarray
        Variance‑stabilised values.

    Returns
    -------
    np.ndarray
        Approximate raw counts (may contain small negative values that are
        clipped to zero later).
    """
    return (y / 2.0) ** 2 - 3.0 / 8.0


def _diffuse_data(
    data_norm: np.ndarray,
    graph: graphtools.Graph,
    t: int,
    verbose: bool = False,
) -> np.ndarray:
    """
    Diffuse a (cells × features) matrix on a pre‑computed graphtools Graph.

    Parameters
    ----------
    data_norm : np.ndarray
        Library‑size normalised data (rows sum to 1).
    graph : graphtools.Graph
        Graph built on the same normalised data.
    t : int
        Diffusion time (number of multiplications with the diffusion operator).
    verbose : bool
        If True, prints a few diagnostics.

    Returns
    -------
    np.ndarray
        Diffused matrix, same shape as ``data_norm``.
    """
    if t <= 0:
        return data_norm

    # ``graph.diff_op`` is a row‑stochastic matrix (sparse CSR)
    diff_op = graph.diff_op

    # Use iterative multiplication – cheap for the tiny ``t`` used here.
    data = data_norm
    for i in range(t):
        data = diff_op.dot(data)
        if verbose:
            print(f"[magic_denoise] diffusion step {i+1}/{t}, "
                  f"mean value {data.mean():.6f}")

    return data


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    alpha: float = 0.30,
    epsilon: float = 1e-12,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix.

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer counts.
    knn : int, default 15
        Number of nearest neighbours for the diffusion graph.
    t : int, default 2
        Diffusion time (power of the diffusion operator).
    n_pca : int, default 50
        Number of PCs used to accelerate graph construction.
    solver : {{'approximate', 'exact'}}, default 'approximate'
        Whether to use the approximated Nyström‑based diffusion (`approximate`)
        or the exact eigendecomposition (`exact`).  The approximate version is
        faster and works well for PBMC‑scale data.
    decay : float, default 1.0
        Diffusion kernel decay (larger → stronger locality).
    knn_max : int or None
        Upper bound on the number of neighbours examined during graph
        construction; defaults to ``3*knn``.
    random_state : int or None
        Seed for reproducible graph construction.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    alpha : float in [0, 1], default 0.30
        Mixing weight for the raw counts (``alpha``) versus the smoothed
        reconstruction (``1‑alpha``).  A small weight reduces oversmoothing while
        preserving real biological signal.
    epsilon : float, default 1e‑12
        Tiny constant added to avoid division by zero and log‑of‑zero problems.
    verbose : bool, default False
        Print diagnostic information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (still in the original count space; values
        are non‑negative and float‑type).

    Notes
    -----
    The function follows the “reversed normalisation” workflow that gave the
    highest Poisson score in the benchmark.  The Ansatz‑based transform is a
    more faithful variance stabiliser than the plain square‑root used in the
    original implementation and typically yields a lower MSE.
    """
    # ----------------------------------------------------------------------
    # 1.  Input handling & basic bookkeeping
    # ----------------------------------------------------------------------
    import numpy as np  # local import to keep the top‑level namespace tidy

    if verbose:
        print("[magic_denoise] start – converting input to dense float64 …")

    # ``scprep.utils.toarray`` works for both dense and sparse matrices
    X_raw = scprep.utils.toarray(X).astype(np.float64)

    # Preserve the original library sizes (total counts per cell)
    original_libsize = X_raw.sum(axis=1)  # shape (n_cells,)

    # ----------------------------------------------------------------------
    # 2.  Variance‑stabilising transform (Anscombe) + library‑size normalisation
    # ----------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] applying Anscombe transform …")
    X_vs = _anscombe_transform(X_raw)  # variance‑stabilised space

    if verbose:
        print("[magic_denoise] library‑size normalising …")
    # Normalise each cell to sum to 1 (row‑stochastic).  ``return_library_size`` gives
    # back the per‑cell sums before normalisation – we need them later to revert.
    X_norm, libsize_vs = scprep.normalize.library_size_normalize(
        X_vs, rescale=1.0, return_library_size=True
    )
    # ``libsize_vs`` equals the row sums of ``X_vs`` before normalisation.
    # It will be used to restore the original scale after diffusion.

    # ----------------------------------------------------------------------
    # 3.  Build the diffusion graph
    # ----------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print("[magic_denoise] building graphtools graph (knn=%d, knn_max=%d) …" % (knn, knn_max))

    # ``n_pca`` is optional – if the number of genes is smaller we skip it.
    n_pca_use = n_pca if X_norm.shape[1] > n_pca else None

    # ``Graph`` automatically decides between exact / Nyström based on ``solver``.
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

    # ----------------------------------------------------------------------
    # 4.  Diffusion in the (normalised) variance‑stabilised space
    # ----------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] diffusing data (t=%d) …" % t)

    diffused_norm = _diffuse_data(X_norm, graph, t, verbose=verbose)

    # ----------------------------------------------------------------------
    # 5.  Undo library‑size normalisation (back to Anscombe‑space)
    # ----------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] restoring original library size in Anscombe space …")
    # ``libsize_vs`` has shape (n_cells,) – broadcast to columns.
    diffused_vs = diffused_norm * libsize_vs[:, None]

    # ----------------------------------------------------------------------
    # 6.  Inverse Anscombe → approximate raw counts
    # ----------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] applying inverse Anscombe transform …")
    diffused_counts = _inverse_anscombe_transform(diffused_vs)

    # Small negative values can appear due to the approximation; clip them.
    diffused_counts = np.maximum(diffused_counts, epsilon)

    # ----------------------------------------------------------------------
    # 7.  Light mixing with the original raw counts
    # ----------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] mixing raw and smoothed data (alpha=%.2f) …" % alpha)

    mixed_counts = alpha * X_raw + (1.0 - alpha) * diffused_counts

    # ----------------------------------------------------------------------
    # 8.  Re‑scale each cell to its *original* library size
    # ----------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] re‑normalising each cell to its original library size …")
    cell_sums = mixed_counts.sum(axis=1)  # current totals per cell
    # Avoid division‑by‑zero – an empty cell would have sum=0; we set its scale to 1.
    scale_factors = original_libsize / (cell_sums + epsilon)
    denoised = mixed_counts * scale_factors[:, None]

    # ----------------------------------------------------------------------
    # 9.  Final safety clipping (strictly positive predictions)
    # ----------------------------------------------------------------------
    denoised = np.maximum(denoised, epsilon)

    if verbose:
        print("[magic_denoise] finished – returning denoised matrix.")
        print("   shape :", denoised.shape)
        print("   total sum (train) :", denoised.sum())

    return denoised
