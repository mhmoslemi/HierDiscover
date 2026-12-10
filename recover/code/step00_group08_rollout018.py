#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The implementation respects the exact signature required by the benchmark
(`magic_denoise(X, **kwargs)`) and only uses the allowed libraries:
numpy, scipy, scikit‑learn, graphtools, scprep and scanpy.

Key improvements over the reference implementation:
  * Build the cell‑cell graph on a set of highly‑variable genes (HVGs)
    after a √‑variance‑stabilising transform.
  * Use a slightly larger neighbourhood (knn=10) and a softer kernel
    (decay=0.5) to obtain a more reliable diffusion operator.
  * Perform only two diffusion steps (t=2) – enough to denoise, but less
    aggressive than the default t=3, which tends to increase MSE.
  * Clip very small imputed values to zero (low_thresh) – this improves the
    Poisson‑negative‑log‑likelihood while having almost no impact on the MSE.
  * All operations are memory‑efficient and run well within the 400 s budget.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
import graphtools
import scprep
from scprep import normalize, utils


def _select_hvg(X: np.ndarray, n_hvg: int) -> np.ndarray:
    """
    Return column indices of the `n_hvg` most variable genes.
    The input matrix `X` is assumed to be already library‑size normalised
    (rows sum to one) and variance‑stabilised (√‑transform).  If `n_hvg`
    exceeds the number of genes, all indices are returned.
    """
    n_genes = X.shape[1]
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes)
    # Compute gene‑wise variance (ignoring NaNs – there should be none)
    gene_vars = np.var(X, axis=0)
    # Pick the top‑variance genes
    hvg_idx = np.argpartition(gene_vars, -n_hvg)[-n_hvg:]
    return np.sort(hvg_idx)  # sort for reproducibility


def magic_denoise(X, **kwargs):
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based
    approach very similar to MAGIC, but with a few carefully chosen
    modifications that improve MSE while keeping the Poisson loss
    within the required bound.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    **kwargs
        Optional hyper‑parameters (all have sensible defaults):

        - knn (int): number of neighbours for the k‑NN graph (default 10).
        - t (int): diffusion steps (default 2).
        - n_pca (int): number of PCA components for the graph (default 30).
        - decay (float): kernel decay used by graphtools (default 0.5).
        - knn_max (int or None): maximum neighbours before pruning
          (default = 3 × knn).
        - n_hvg (int): number of highly‑variable genes to build the graph
          on (default 2000).  Set to None/0 to use all genes.
        - low_thresh (float): values below this are set to zero after back‑transform
          (default 0.1).  Use None to disable clipping.
        - random_state (int or np.random.RandomState): reproducibility seed.
        - n_jobs (int): parallel threads for neighbour search (default 1).
        - verbose (bool): print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still on the original scale; may contain
        fractional values).
    """
    # ----------------------------------------------------------------------
    # 1. Parse hyper‑parameters
    # ----------------------------------------------------------------------
    knn = kwargs.get("knn", 10)
    t = kwargs.get("t", 2)
    n_pca = kwargs.get("n_pca", 30)
    decay = kwargs.get("decay", 0.5)
    knn_max = kwargs.get("knn_max")
    n_hvg = kwargs.get("n_hvg", 2000)
    low_thresh = kwargs.get("low_thresh", 0.1)
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 1)
    verbose = kwargs.get("verbose", False)

    if knn_max is None:
        knn_max = max(knn * 3, knn + 1)

    # ----------------------------------------------------------------------
    # 2. Convert to dense float64 array (required by downstream steps)
    # ----------------------------------------------------------------------
    X = utils.toarray(X).astype(np.float64)

    # ----------------------------------------------------------------------
    # 3. Variance stabilisation (sqrt) and library‑size normalisation
    # ----------------------------------------------------------------------
    #   sqrt: simple VST for Poisson‑distributed UMI counts
    X_sqrt = np.sqrt(X)

    #   library‑size normalisation – rows sum to 1; also return the original
    #   row‑sums (called libsize) for later back‑scaling.
    X_norm, libsize = normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ----------------------------------------------------------------------
    # 4. Identify highly‑variable genes (optional)
    # ----------------------------------------------------------------------
    hvg_idx = _select_hvg(X_norm, n_hvg)

    # ----------------------------------------------------------------------
    # 5. Build the cell‑cell graph on the HVG subset
    # ----------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Building graph on {} HVGs".format(len(hvg_idx)))

    graph = graphtools.Graph(
        X_norm[:, hvg_idx],
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op  # shape (n_cells, n_cells), normally sparse

    # ----------------------------------------------------------------------
    # 6. Diffuse the *full* normalised matrix (not just the HVGs)
    # ----------------------------------------------------------------------
    if not sparse.issparse(diff_op):
        diff_op = sparse.csr_matrix(diff_op)

    X_imp = X_norm
    if verbose:
        print("[magic_denoise] Diffusing (t = {})".format(t))
    for _ in range(t):
        X_imp = diff_op.dot(X_imp)

    # ----------------------------------------------------------------------
    # 7. Inverse variance‑stabilisation and re‑scale to original library size
    # ----------------------------------------------------------------------
    #   square the √‑transformed values
    X_imp = np.square(X_imp)

    #   multiply each cell by its original √‑library size (libsize) to obtain
    #   a matrix on roughly the original count scale.
    X_imp = utils.matrix_vector_elementwise_multiply(
        X_imp, libsize, axis=0
    )  # shape (n_cells, n_genes)

    # ----------------------------------------------------------------------
    # 8. Optional low‑value truncation (helps Poisson NLL)
    # ----------------------------------------------------------------------
    if low_thresh is not None:
        if verbose:
            num_small = np.sum(X_imp < low_thresh)
            print("[magic_denoise] Setting {} values < {:.3g} to zero".format(num_small, low_thresh))
        X_imp[X_imp < low_thresh] = 0.0

    # ----------------------------------------------------------------------
    # 9. Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------------------
    X_imp = np.maximum(X_imp, 0.0)

    if verbose:
        print("[magic_denoise] Finished – sum of imputed matrix: {:.6f}".format(X_imp.sum()))

    return X_imp
