# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser.

The new version works in log‑CPM space (the same space that is used for the
MSE evaluation) and smooths only on a set of highly‑variable genes.  Afterwards
the data are transformed back to the raw‑count scale.  A small amount of the
original (unsmoothed) signal is re‑mixed (parameter ``alpha``) to keep the
global Poisson loss high‑quality while still reducing the log‑MSE.

The implementation follows the API required by the competition
(`magic_denoise(X, **kwargs)`) and uses only the allowed packages:
numpy, scipy, scikit‑learn, graphtools, scprep and scanpy.
"""

from __future__ import annotations
import numpy as np
import scipy.sparse
import graphtools
import scprep
import warnings

# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------


def _log_cpm_transform(counts: np.ndarray, target_sum: float = 1e4) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert raw counts to log‑CPM (log1p of counts scaled to `target_sum` per cell).

    Returns
    -------
    log_cpm : np.ndarray
        Log‑CPM matrix (shape = counts.shape, dtype = float64).
    lib_sizes : np.ndarray
        Original library sizes (sum of raw counts per cell).  Shape = (n_cells,).
    """
    # Compute per‑cell library sizes
    lib_sizes = counts.sum(axis=1).astype(np.float64)
    # Guard against empty cells (unlikely but possible)
    zero_lib = lib_sizes == 0
    if np.any(zero_lib):
        warnings.warn("Found cells with zero library size – they will stay zero after denoising.")
        lib_sizes[zero_lib] = 1.0  # avoid division by zero; their contribution stays zero

    # Scale to CPM (target_sum per cell)
    scale_factors = target_sum / lib_sizes  # shape (n_cells,)
    # broadcasting: (n_cells,1) * (n_cells, n_genes)
    cpm = counts * scale_factors[:, None]

    # Log‑transform
    log_cpm = np.log1p(cpm)

    return log_cpm, lib_sizes


def _inverse_log_cpm_transform(log_cpm: np.ndarray,
                               lib_sizes: np.ndarray,
                               target_sum: float = 1e4) -> np.ndarray:
    """
    Convert log‑CPM back to raw‑count space (fractional counts are allowed).

    Parameters
    ----------
    log_cpm : np.ndarray, shape (n_cells, n_genes)
        Log‑CPM matrix.
    lib_sizes : np.ndarray, shape (n_cells,)
        Original library sizes (sum of raw counts per cell).
    target_sum : float, default 1e4
        The CPM scaling that was used in the forward transform.

    Returns
    -------
    raw_est : np.ndarray, shape (n_cells, n_genes)
        Estimated raw counts (float).  Values are non‑negative.
    """
    # Undo log1p
    cpm_est = np.expm1(log_cpm)          # CPM (counts per target_sum)
    # Undo CPM scaling: raw = CPM * libsize / target_sum
    raw_est = cpm_est * (lib_sizes[:, None] / target_sum)
    # Numerical issues can produce tiny negatives – clip
    np.maximum(raw_est, 0, out=raw_est)
    return raw_est


def _select_hvg(log_cpm: np.ndarray, n_hvg: int = 2000) -> np.ndarray:
    """
    Choose highly‑variable genes based on variance in log‑CPM space.

    Parameters
    ----------
    log_cpm : np.ndarray, shape (n_cells, n_genes)
        Log‑CPM data.
    n_hvg : int, default 2000
        Number of genes to retain.  If the dataset contains fewer genes,
        all are returned.

    Returns
    -------
    idx : np.ndarray, dtype=int
        Indices of the selected genes (length = min(n_hvg, n_genes)).
    """
    n_cells, n_genes = log_cpm.shape
    if n_hvg >= n_genes:
        return np.arange(n_genes, dtype=int)

    # Gene‑wise variance (ddof=1 for unbiased estimate)
    gene_var = np.var(log_cpm, axis=0, ddof=1)
    # Choose top‑n_hvg by variance
    idx = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    # argpartition does not guarantee sorted order – sort for reproducibility
    idx = np.sort(idx)
    return idx.astype(int)


def _build_knn_graph(
    data: np.ndarray,
    knn: int = 10,
    n_pca: int | None = 50,
    decay: float = 2.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
) -> graphtools.Graph:
    """
    Construct a k‑NN affinity graph with Graphtools.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Input matrix on which the graph is built (e.g. log‑CPM of HVGs).
    knn, n_pca, decay, knn_max, random_state, n_jobs
        Passed straight to :class:`graphtools.Graph`.

    Returns
    -------
    graph : graphtools.Graph
        Graph object, ready for diffusion.
    """
    if knn_max is None:
        knn_max = knn * 3

    # `n_pca` is ignored automatically by Graph when it exceeds dimensionality.
    graph = graphtools.Graph(
        data,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=False,
    )
    return graph


def _diffuse_log(
    log_cpm: np.ndarray,
    diff_op: scipy.sparse.spmatrix,
    t: int = 2,
    verbose: bool = False,
) -> np.ndarray:
    """
    Apply diffusion in log‑CPM space.

    Parameters
    ----------
    log_cpm : np.ndarray, shape (n_cells, n_genes)
        Log‑CPM data to be smoothed.
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator produced by Graphtools.
    t : int, default 2
        Number of diffusion steps (power of the Markov operator).
    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    smoothed : np.ndarray, shape (n_cells, n_genes)
        Diffused log‑CPM matrix.
    """
    smoothed = log_cpm.copy()
    for step in range(t):
        smoothed = diff_op.dot(smoothed)
        if verbose:
            print(f"[magic_denoise] diffusion step {step + 1}/{t}")
    return smoothed


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 30,
    decay: float = 2.0,
    n_hvg: int = 2000,
    alpha: float = 0.2,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based (MAGIC) approach
    that works in log‑CPM space and restricts the affinity graph to highly‑
    variable genes.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (sparse or dense).
    knn : int, default 15
        Number of nearest neighbours for the affinity graph.
    t : int, default 2
        Number of diffusion steps (power of the Markov operator).
    n_pca : int, default 30
        Number of PCA components used internally by Graphtools.
    decay : float, default 2.0
        Kernel decay – larger values give a more local affinity.
    n_hvg : int, default 2000
        Number of highly‑variable genes to use for graph construction.
    alpha : float, default 0.2
        Weight of the original (unsmoothed) signal in the final mixture.
        ``final_log = alpha * original_log + (1‑alpha) * diffused_log``.
    random_state : int or None
        Seed for neighbour search (reproducibility).
    n_jobs : int, default 2
        Number of CPU cores used by Graphtools.
    verbose : bool, default False
        Print diagnostic information.
    **kwargs
        Unused – kept for compatibility with earlier API versions.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, same shape as the input.
    """
    # ------------------------------------------------------------------
    # 1.  Load data (dense float64) and keep the original library sizes
    # ------------------------------------------------------------------
    X_dense = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    if verbose:
        print("[magic_denoise] raw matrix:", X_dense.shape)

    # ------------------------------------------------------------------
    # 2.  Log‑CPM transformation (same transform that will be used for MSE)
    # ------------------------------------------------------------------
    log_cpm, lib_sizes = _log_cpm_transform(X_dense, target_sum=1e4)
    if verbose:
        print("[magic_denoise] log‑CPM shape:", log_cpm.shape)
        print("[magic_denoise] library size stats – min: %.1f, max: %.1f, mean: %.1f"
              % (lib_sizes.min(), lib_sizes.max(), lib_sizes.mean()))

    # ------------------------------------------------------------------
    # 3.  Select highly‑variable genes for graph construction
    # ------------------------------------------------------------------
    hvg_idx = _select_hvg(log_cpm, n_hvg=n_hvg)
    if verbose:
        print(f"[magic_denoise] selected {len(hvg_idx)} HVGs (out of {log_cpm.shape[1]})")

    # ------------------------------------------------------------------
    # 4.  Build the k‑NN affinity graph on the HVG sub‑matrix
    # ------------------------------------------------------------------
    graph = _build_knn_graph(
        data=log_cpm[:, hvg_idx],
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=None,          # defaults to 3 * knn inside the helper
        random_state=random_state,
        n_jobs=n_jobs,
    )
    if verbose:
        print("[magic_denoise] Graph built – cells:", graph.n_vertices,
              "edges (nnz):", graph.diff_op.nnz)

    # ------------------------------------------------------------------
    # 5.  Diffuse the *full* log‑CPM matrix using the cell‑cell operator
    # ------------------------------------------------------------------
    diffused_log = _diffuse_log(log_cpm, graph.diff_op, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 6.  Blend original and diffused signals (shrinkage)
    # ------------------------------------------------------------------
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be between 0 and 1")
    blended_log = alpha * log_cpm + (1.0 - alpha) * diffused_log

    # ------------------------------------------------------------------
    # 7.  Invert the log‑CPM transform back to a (fractional) count matrix
    # ------------------------------------------------------------------
    denoised_counts = _inverse_log_cpm_transform(blended_log, lib_sizes, target_sum=1e4)

    if verbose:
        print("[magic_denoise] finished – denoised matrix stats:",
              denoised_counts.min(), denoised_counts.max(),
              "mean:", denoised_counts.mean(),
              "total sum:", denoised_counts.sum())

    return denoised_counts
