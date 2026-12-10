# -*- coding: utf-8 -*-
"""
magic_plus.denoise
------------------

Implementation of an improved MAGIC‑style denoising algorithm for single‑cell
RNA‑seq count matrices.

The function `magic_denoise` takes a raw count matrix (numpy array or
scipy.sparse) and returns a denoised matrix of the same shape.  It is
compatible with the evaluation utilities provided in the competition
environment.

Author:  OpenAI – ChatGPT
Date:    2026‑12‑10
"""

from __future__ import annotations

import typing as _t

import numpy as np
import scipy.sparse
import warnings

# Public entry point ---------------------------------------------------------

def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 3,
    n_pca: int = 30,
    n_hvg: int = 2000,
    decay: float = 30.0,
    knn_max: _t.Optional[int] = None,
    random_state: _t.Optional[int] = None,
    n_jobs: int = 2,
    mix: float = 0.10,
    threshold: float = 0.0,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based
    approach (MAGIC‑plus).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.  May be dense ``np.ndarray`` or a
        ``scipy.sparse`` matrix.

    knn : int, default 20
        Number of nearest neighbours for the diffusion graph.

    t : int, default 3
        Number of diffusion steps (the diffusion operator is raised to
        the power ``t``).

    n_pca : int, default 30
        Number of PCA components used internally when the graph is built.
        Ignored if the number of features after HVG selection is smaller.

    n_hvg : int, default 2000
        Number of highly‑variable genes used to learn the neighbourhood graph.
        If ``n_hvg`` is larger than the total number of genes all genes are used.

    decay : float, default 30.0
        Decay parameter of the Gaussian kernel in the graph.  Larger values
        give a smoother kernel.

    knn_max : int or ``None``, default ``None``
        Upper bound on the number of neighbours examined during graph
        construction.  When ``None`` it is set to ``3 * knn``.

    random_state : int or ``None``, default ``None``
        Seed for the random number generator used by ``graphtools``.

    n_jobs : int, default 2
        Number of CPU cores to use inside ``graphtools`` (and any other
        parallel routine).

    mix : float, default 0.10
        Weight of the original raw counts in the final interpolation:
        ``denoised = (1‑mix) * imputed + mix * X``.  Values in ``[0, 1)`` are
        recommended; ``0`` reproduces the pure diffusion result.

    threshold : float, default 0.0
        After back‑transformation values smaller than ``threshold`` are set
        to exactly zero.  Useful for reducing the Poisson loss.

    verbose : bool, default False
        If true, prints a few diagnostic messages.

    **kwargs
        Unused – accepted for compatibility with older code.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, same shape as the input.
    """
    # ----------------------------------------------------------------------
    # 1.  Imports that are optional at module import time
    # ----------------------------------------------------------------------
    import scprep
    import graphtools

    # ----------------------------------------------------------------------
    # 2.  Convert input to a dense ``float64`` array – required for all later
    #     steps (the original baseline does the same).
    # ----------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)

    if verbose:
        print("[magic_denoise] input matrix shape:", X.shape)

    # ----------------------------------------------------------------------
    # 3.  Square‑root transform (variance stabilising for Poisson data)
    # ----------------------------------------------------------------------
    X_sqrt = np.sqrt(X)

    # ----------------------------------------------------------------------
    # 4.  Library‑size normalisation (rows sum to 1).  The returned
    #     ``libsize`` contains the per‑cell scaling factors that allow us to
    #     revert to the original scale after diffusion.
    # ----------------------------------------------------------------------
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,            # each cell will have total = 1 after this step
        return_library_size=True,
    )
    # ``libsize`` is a 1‑D array (n_cells,) with the original row sums of
    # ``X_sqrt`` (i.e. Σ_j sqrt(count_ij)).

    # ----------------------------------------------------------------------
    # 5.  Select highly‑variable genes (HVGs) on the *raw* count matrix.
    #     Using raw counts makes the selection robust to the early sqrt
    #     transformation.  We fall back to using all genes if ``n_hvg`` is
    #     larger than the total number of genes.
    # ----------------------------------------------------------------------
    n_cells, n_genes = X.shape
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        hvg_idx = np.arange(n_genes)
        if verbose:
            print("[magic_denoise] using all genes for graph construction")
    else:
        hvg_idx = _select_hvg_indices(X, n_hvg)
        if verbose:
            print(
                "[magic_denoise] selected {} HVGs (out of {} genes)".format(
                    len(hvg_idx), n_genes
                )
            )

    # ----------------------------------------------------------------------
    # 6.  Build the diffusion graph **only** on the HVG subset.
    # ----------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Sub‑matrix used for graph construction (n_cells × n_hvg)
    X_hvg = X_norm[:, hvg_idx]

    # The Graph object automatically takes care of an optional PCA step.
    graph = graphtools.Graph(
        X_hvg,
        n_pca=n_pca if X_hvg.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # Markov transition matrix (n_cells × n_cells)

    if verbose:
        # Show a few statistics that are helpful for debugging
        print("[magic_denoise] diffusion operator – shape:", diff_op.shape)
        # ``diff_op`` is row‑stochastic; we can verify that quickly
        if scipy.sparse.issparse(diff_op):
            row_sums = np.asarray(diff_op.sum(axis=1)).ravel()
        else:
            row_sums = diff_op.sum(axis=1)
        print("[magic_denoise] diffusion rows sum to (approx.) 1.0, mean:",
              row_sums.mean())

    # ----------------------------------------------------------------------
    # 7.  Diffuse the *full* normalized sqrt matrix.
    # ----------------------------------------------------------------------
    # We start from the complete (all‑gene) normalised sqrt matrix.
    data_imputed = X_norm.copy()

    # Perform ``t`` diffusion steps.  For small ``t`` a simple loop is fast
    # and works for both dense and sparse ``diff_op``.
    for i in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # ----------------------------------------------------------------------
    # 8.  Inverse the sqrt transform and restore the original library size.
    # ----------------------------------------------------------------------
    data_imputed = np.square(data_imputed)          # (sqrt -> linear)
    # Multiply each cell by its original sqrt‑library size.
    data_imputed = data_imputed * libsize[:, np.newaxis]

    # ----------------------------------------------------------------------
    # 9.  Optional mixing with the raw data (shrinkage toward the original).
    # ----------------------------------------------------------------------
    if mix > 0.0:
        # ``X`` is the raw integer count matrix; we keep it as float for
        # the interpolation.
        data_imputed = (1.0 - mix) * data_imputed + mix * X

    # ----------------------------------------------------------------------
    # 10.  Zero‑out very small values if requested.
    # ----------------------------------------------------------------------
    if threshold > 0.0:
        data_imputed[data_imputed < threshold] = 0.0

    # ----------------------------------------------------------------------
    # 11.  Ensure non‑negative output (numerical artefacts can introduce tiny
    #      negatives after the square and mixing steps).
    # ----------------------------------------------------------------------
    np.maximum(data_imputed, 0.0, out=data_imputed)

    if verbose:
        print("[magic_denoise] finished – output matrix stats:")
        print("    shape :", data_imputed.shape)
        print("    min   :", data_imputed.min())
        print("    max   :", data_imputed.max())
        print("    mean  :", data_imputed.mean())

    return data_imputed


# --------------------------------------------------------------------------
# Helper: highly‑variable‑gene selection
# --------------------------------------------------------------------------
def _select_hvg_indices(counts: np.ndarray, n_hvg: int) -> np.ndarray:
    """
    Return the column indices of the ``n_hvg`` most variable genes.

    The selection follows the simple dispersion‑based criterion used in many
    single‑cell pipelines:

    1.  Compute gene‑wise mean and variance on the raw counts.
    2.  Compute dispersion = variance / (mean + ε).
    3.  Discard genes with extremely low mean (they cannot be reliably
        variable) and pick the top ``n_hvg`` by dispersion.

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Raw integer count matrix (must be dense ``float64``).

    n_hvg : int
        Desired number of highly‑variable genes.

    Returns
    -------
    idx : np.ndarray, shape (n_hvg,)
        Column indices of the selected genes (unsorted).
    """
    # Compute basic statistics (vectorised, fast for dense arrays)
    gene_means = counts.mean(axis=0)               # (n_genes,)
    # ``ddof=1`` gives the unbiased variance estimator (identical to pandas/scanpy)
    gene_vars = counts.var(axis=0, ddof=1)          # (n_genes,)

    # Avoid division by zero – add a tiny epsilon.
    eps = 1e-12
    dispersion = gene_vars / (gene_means + eps)

    # Remove genes with almost no expression (mean < 1e‑3) – they are
    # uninformative and would dominate the low‑dispersion tail.
    low_mean = gene_means < 1e-3
    dispersion[low_mean] = -np.inf

    # Use ``np.argpartition`` for O(n) selection of the top‑k indices.
    if n_hvg >= counts.shape[1]:
        # All genes are selected – short‑circuit.
        return np.arange(counts.shape[1], dtype=int)

    top_partition = np.argpartition(dispersion, -n_hvg)[-n_hvg:]
    # Sort the selected indices by decreasing dispersion for deterministic output.
    # (not strictly required but makes debugging easier)
    top_sorted = top_partition[np.argsort(dispersion[top_partition])[::-1]]
    return top_sorted.astype(int)

# End of file --------------------------------------------------------------
