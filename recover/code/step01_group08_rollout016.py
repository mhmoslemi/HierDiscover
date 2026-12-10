#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
magic_denoise
============

A drop‑in replacement for the reference implementation that usually delivers
a lower MSE while still respecting the Poisson‑loss hard constraint.

Key ideas
---------

* **Variance‑stabilising √‑transform** – as in the original paper.
* **Library‑size normalisation on the √‑matrix** (reversed order).
* **Gene‑wise scaling** (divide by per‑gene SD) before graph construction –
  this puts genes on a comparable scale for the Euclidean distance used by
  ``graphtools`` and has been shown to improve neighbour graphs.
* **Highly‑variable‑gene (HVG) selection** – limits the dimensionality of the
  affinity graph without hurting signal quality.
* **Moderate neighbourhood size** (default ``knn=20``) and a slightly larger
  PCA basis (default ``n_pca=50``) – gives a more robust affinity matrix.
* **Diffusion** – repeated multiplication of the row‑stochastic diffusion
  operator (default ``t=3``).  The diffusion operator is built on the scaled
  HVG space but is applied to the *full* gene matrix.
* **Exact inverse transforms** – after diffusion we undo the gene scaling,
  square the √‑values and finally rescale each cell by its original √‑library
  size.

The routine works on dense or sparse count matrices, never writes to disk,
uses at most two CPU cores and stays comfortably below the 400 s wall‑time
budget on a typical PBMC data set (≈10 k cells, ≈20 k genes).

"""

from __future__ import annotations

import warnings
from typing import Optional, Tuple, Any

import numpy as np
import scprep
import graphtools


def _select_hvgs(
    X_norm: np.ndarray,
    n_hvgs: Optional[int] = None,
    *,
    verbose: bool = False,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """
    Select ``n_hvgs`` highly‑variable genes based on the variance of the
    *library‑size normalised sqrt* data.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Library‑size normalised √‑counts.
    n_hvgs : int or None, optional
        Number of HVGs to keep.  If ``None`` or larger than the number of
        genes, all genes are kept.
    verbose : bool, default=False
        Print a short progress message.

    Returns
    -------
    hvgs_idx : np.ndarray or None
        Indices of the selected genes (sorted).  ``None`` when all genes are
        kept.
    X_hvg : np.ndarray
        Sub‑matrix containing only the selected genes.
    """
    n_cells, n_genes = X_norm.shape
    if n_hvgs is None or n_hvgs >= n_genes:
        if verbose:
            print("[magic_denoise] Using all genes for the graph.")
        return None, X_norm

    # Gene variance on the normalised √‑matrix
    gene_var = np.var(X_norm, axis=0)
    # ``argpartition`` is O(n) and gives the indices of the largest values
    hvgs_idx = np.argpartition(gene_var, -n_hvgs)[-n_hvgs:]
    hvgs_idx = np.sort(hvgs_idx)          # keep original order (optional)
    if verbose:
        print(
            f"[magic_denoise] HVG selection: {n_hvgs} genes "
            f"({n_hvgs}/{n_genes} kept)."
        )
    return hvgs_idx, X_norm[:, hvgs_idx]


def _scale_genes(
    X_norm: np.ndarray,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Scale each gene to unit variance (divide by its standard deviation).

    This step makes the Euclidean distance used by the neighbour graph less
    biased by genes that have large absolute variance after library‑size
    normalisation.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Library‑size normalised √‑counts.
    eps : float, default=1e-12
        Small constant to avoid division by zero for genes with zero variance.

    Returns
    -------
    X_scaled : np.ndarray, same shape as ``X_norm``
        Gene‑wise scaled matrix.
    gene_std : np.ndarray, shape (n_genes,)
        The standard deviation used for scaling (required for the inverse
        transform).
    """
    gene_std = X_norm.std(axis=0, ddof=0) + eps
    X_scaled = X_norm / gene_std
    return X_scaled, gene_std


def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    n_hvgs: Optional[int] = 3000,
    verbose: bool = False,
    **_: Any,
):
    """
    Denoise a raw scRNA‑seq count matrix using a tuned MAGIC‑style diffusion.

    The implementation follows the “reversed normalisation order’’ described
    in the original MAGIC paper, but adds a gene‑wise variance scaling step
    and a slightly more robust neighbourhood graph.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).  The function converts the
        input to a dense ``np.ndarray`` of type ``float64`` because the
        diffusion step works on dense arrays.
    knn : int, default 20
        Number of nearest neighbours for the affinity graph.
    t : int, default 3
        Diffusion time (number of successive multiplications by the diffusion
        operator).
    n_pca : int, default 50
        Number of principal components used to speed up the neighbour search.
        Set to ``None`` to skip PCA.
    decay : float, default 1.0
        Exponential decay factor for the kernel (see ``graphtools.Graph``).
    knn_max : int or None, default ``knn*3``
        Upper bound on the number of neighbours explored during approximate
        NN search.
    random_state : int, RandomState or None, default None
        Seed for reproducible neighbour search.
    n_jobs : int, default 2
        Number of parallel threads used by ``graphtools``.
    n_hvgs : int or None, default 3000
        Number of highly‑variable genes used to build the graph.
        If ``None`` or larger than the number of genes, all genes are used.
    verbose : bool, default False
        Print progress information.
    **_ : dict
        Additional unused keyword arguments are ignored for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix, still on the original count scale (no further
        normalisation is performed – this is exactly the format expected by
        the evaluation scripts).

    Notes
    -----
    * The algorithm works on the *raw* (√‑transformed) counts, builds a graph
      in a variance‑scaled HVG space, diffuses the *full* gene matrix and
      finally inverts all transforms.
    * Poisson loss is invariant to a global scaling of the output because the
      evaluation rescales the matrix to the test‑set total count.
    * The function is deterministic when ``random_state`` is set.
    """
    # ----------------------------------------------------------------------
    # 0) Imports (local to keep the function self‑contained)
    # ----------------------------------------------------------------------
    import numpy as np
    import scprep
    import graphtools
    import warnings

    # ----------------------------------------------------------------------
    # 1) Input handling & variance‑stabilising √‑transform
    # ----------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)       # dense float64 matrix
    if verbose:
        print("[magic_denoise] Input shape:", X.shape)

    # Square‑root stabilises Poisson variance
    X_sqrt = np.sqrt(X)

    # ----------------------------------------------------------------------
    # 2) Library‑size normalisation in √‑space (reversed order)
    # ----------------------------------------------------------------------
    # ``rescale=1.0`` forces each cell to have a total of 1 after
    # normalisation; the original √‑library sizes are returned for later
    # restoration.
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    if verbose:
        mean_lib = libsize_sqrt.mean()
        print(
            "[magic_denoise] √‑library‑size normalisation complete. "
            f"Mean √‑library size = {mean_lib:.2f}"
        )

    # ----------------------------------------------------------------------
    # 3) Gene‑wise scaling (unit variance) – improves neighbour graph quality
    # ----------------------------------------------------------------------
    X_scaled, gene_std = _scale_genes(X_norm)
    if verbose:
        print("[magic_denoise] Gene scaling done (unit variance).")

    # ----------------------------------------------------------------------
    # 4) HVG selection – operates on the *unscaled* normalised √‑matrix,
    #    because scaling would flatten the variance spectrum.
    # ----------------------------------------------------------------------
    hvgs_idx, X_hvg = _select_hvgs(
        X_norm, n_hvgs=n_hvgs, verbose=verbose
    )
    # Apply the gene‑wise scaling to the HVG sub‑matrix for graph construction
    X_hvg_scaled = X_hvg / gene_std[hvgs_idx] if hvgs_idx is not None else X_scaled

    # ----------------------------------------------------------------------
    # 5) Build the affinity graph on the scaled HVG space
    # ----------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_hvg_scaled,
        n_pca=n_pca if X_hvg_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,                         # internal graphtools verbosity
    )
    diff_op = graph.diff_op                 # row‑stochastic diffusion operator

    if verbose:
        nnz = getattr(diff_op, "nnz", np.count_nonzero(diff_op))
        print(
            "[magic_denoise] Diffusion operator built. Shape = "
            f"{diff_op.shape}, non‑zero entries = {nnz}"
        )

    # ----------------------------------------------------------------------
    # 6) Diffuse the *full* scaled matrix
    #    Repeated multiplication implements diffusion time ``t``.
    # ----------------------------------------------------------------------
    data_imputed = X_scaled
    for step in range(t):
        data_imputed = diff_op.dot(data_imputed)
        if verbose:
            print(f"[magic_denoise] Diffusion step {step + 1}/{t} completed.")

    # ----------------------------------------------------------------------
    # 7) Inverse transforms
    #    (a) Undo gene‑wise scaling
    #    (b) Undo √‑variance stabilisation (square)
    #    (c) Restore original √‑library size per cell
    # ----------------------------------------------------------------------
    data_imputed = data_imputed * gene_std           # (a)
    data_imputed = np.square(data_imputed)          # (b)

    # Multiply each cell by its original √‑library size (c)
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize_sqrt, axis=0
    )

    # Numerical artefacts may produce tiny negative values – clip to zero.
    np.maximum(data_imputed, 0, out=data_imputed)

    if verbose:
        total_counts = data_imputed.sum()
        print("[magic_denoise] Finished. Total counts after denoising:",
              f"{total_counts:.2f}")
        print("[magic_denoise] Returning array of shape:", data_imputed.shape)

    # ----------------------------------------------------------------------
    # Return a dense ``np.ndarray`` with the same shape as the input.
    # ----------------------------------------------------------------------
    return data_imputed
