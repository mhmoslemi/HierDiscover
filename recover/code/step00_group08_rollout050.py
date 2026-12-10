# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

Key ideas
---------
*   √‑transform (variance stabilisation) + per‑cell library normalisation.
*   Gene‑wise z‑scoring before building the diffusion graph.
*   Exact diffusion (t steps of the Markov operator) on the scaled space.
*   Inverse transforms (z‑score → √‑space → raw counts) and a final
    re‑normalisation to the original library size.
*   Tiny numeric safeguards (clip negatives, avoid division by zero).

The function returns a dense ``np.ndarray`` of the same shape as the
input count matrix.  All helper code lives at top level – no closures or
lambda‑tricks – and only the permitted libraries are imported.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

import scprep
import graphtools


def _scale_genewise(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Z‑score each gene (column) of ``X`` and return the scaled matrix together
    with the means and standard deviations needed for the inverse transform.

    Parameters
    ----------
    X : np.ndarray
        Gene‑wise matrix (cells × genes) that is already per‑cell library‑normalised.

    Returns
    -------
    X_scaled : np.ndarray
        Zero‑mean, unit‑variance version of ``X``.
    gene_mean : np.ndarray
        1‑D array of column means (shape ``(n_genes,)``).
    gene_std : np.ndarray
        1‑D array of column standard deviations (shape ``(n_genes,)``).  Values
        smaller than ``1e-6`` are replaced by ``1.0`` to avoid division by zero.
    """
    gene_mean = X.mean(axis=0)
    gene_std = X.std(axis=0)

    # Numerical safeguard for genes with (near) zero variance
    eps = 1e-6
    gene_std = np.where(gene_std < eps, 1.0, gene_std)

    X_scaled = (X - gene_mean) / gene_std
    return X_scaled, gene_mean, gene_std


def _inverse_genewise(
    X_scaled: np.ndarray, gene_mean: np.ndarray, gene_std: np.ndarray
) -> np.ndarray:
    """
    Undo the gene‑wise z‑scoring performed by ``_scale_genewise``.
    """
    return X_scaled * gene_std + gene_mean


def _diffuse_data(
    graph: graphtools.Graph,
    data: np.ndarray,
    t: int,
    verbose: bool = False,
) -> np.ndarray:
    """
    Perform ``t`` steps of diffusion using the Markov operator stored in
    ``graph.diff_op``.  ``data`` must be in the same space that the graph
    was built on (i.e. after any internal PCA reduction).

    The function works with both dense and sparse diffusion matrices.
    """
    diff_op = graph.diff_op  # usually a CSR sparse matrix

    # Use the iterative approach (fast for modest ``t`` and avoids dense
    # matrix powers).  For a single step we just return ``data`` transformed.
    data_imputed = data
    for i in range(t):
        data_imputed = diff_op.dot(data_imputed)
        if verbose:
            # small diagnostic that does not impact runtime
            summed = data_imputed.sum()
            print(f"    [magic_denoise] diffusion step {i+1}/{t}, sum={summed:.6f}")
    return data_imputed


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    gene_std_min: float = 1e-6,
    min_libsize: float = 1e-12,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts (can be dense or sparse).
    knn : int, default 10
        Number of neighbours for the k‑NN graph.
    t : int, default 3
        Number of diffusion steps (the diffusion exponent).
    n_pca : int, default 50
        Dimensionality of the internal PCA used by :class:`graphtools.Graph`.
        If the number of genes is smaller than ``n_pca`` the value is ignored.
    solver : {"exact", "approximate"}, default "exact"
        Whether to use the exact (PCA‑back‑transformed) data or the
        low‑dimensional ``data_nu`` representation for diffusion.
    decay : float, default 1.0
        Decay factor for the kernel used by ``graphtools``.
    knn_max : int | None, default None
        Upper bound for the number of neighbours examined internally.
        If ``None`` it is set to ``3 * knn``.
    random_state : int | None, default None
        Random seed for the neighbour search.
    n_jobs : int, default 2
        Parallelism for neighbour search.
    verbose : bool, default False
        Print diagnostic messages.
    gene_std_min : float, default 1e-6
        Minimal standard deviation used when z‑scoring genes.
    min_libsize : float, default 1e-12
        Small constant to avoid division by zero for empty cells.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix.  The output has the same shape as the
        input and can be fed directly to the provided ``evaluate_*`` functions.
    """
    # --------------------------------------------------------------------- #
    # 1.  Basic conversion and bookkeeping
    # --------------------------------------------------------------------- #
    if knn_max is None:
        knn_max = knn * 3

    # Ensure a dense ``float64`` matrix – required for the sqrt & scaling steps
    X = scprep.utils.toarray(X).astype(np.float64)

    # Original library size (sum of raw UMIs per cell).  Used later to keep the
    # total counts realistic after denoising.
    raw_libsize = X.sum(axis=1, keepdims=True)               # (n_cells, 1)

    # --------------------------------------------------------------------- #
    # 2.  Variance‑stabilising √‑transform and per‑cell library normalisation
    # --------------------------------------------------------------------- #
    X_sqrt = np.sqrt(X)                                      # sqrt‑VST

    libsize_sqrt = X_sqrt.sum(axis=1, keepdims=True)         # row sum of sqrt matrix
    libsize_sqrt = np.where(libsize_sqrt == 0, min_libsize, libsize_sqrt)

    X_norm = X_sqrt / libsize_sqrt                            # each cell now sums to 1

    # --------------------------------------------------------------------- #
    # 3.  Gene‑wise z‑scoring (centering + scaling)
    # --------------------------------------------------------------------- #
    X_scaled, gene_mean, gene_std = _scale_genewise(X_norm)

    # --------------------------------------------------------------------- #
    # 4.  Build the diffusion graph on the scaled data
    # --------------------------------------------------------------------- #
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose the representation that matches the requested solver
    if solver == "approximate":
        # ``data_nu`` is already the (low‑dimensional) representation used by
        # the approximate solver.
        data_for_diffusion = graph.data_nu
    else:
        # ``graph.data`` is the (potentially PCA‑reduced) dense matrix.
        data_for_diffusion = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------------- #
    # 5.  Diffuse for ``t`` steps
    # --------------------------------------------------------------------- #
    data_diffused = _diffuse_data(graph, data_for_diffusion, t, verbose=verbose)

    # --------------------------------------------------------------------- #
    # 6.  Inverse transformations
    # --------------------------------------------------------------------- #
    if solver != "approximate":
        # Bring the diffused data back to the original gene‑wise scaled space
        data_diffused = graph.inverse_transform(data_diffused, columns=None)

    # Undo gene‑wise z‑scoring
    X_imputed_norm = _inverse_genewise(data_diffused, gene_mean, gene_std)

    # Numerical safeguard – the diffusion can produce tiny negative values
    X_imputed_norm = np.maximum(X_imputed_norm, 0.0)

    # Undo per‑cell √‑library normalisation
    X_imputed_sqrt = X_imputed_norm * libsize_sqrt

    # Undo the √‑transform (squared gives back count‑scale)
    X_imputed_raw = np.square(X_imputed_sqrt)

    # --------------------------------------------------------------------- #
    # 7.  Final re‑scaling to the original library size
    # --------------------------------------------------------------------- #
    # After the previous steps the total counts per cell may have drifted.
    # Rescaling each cell to its original UMI sum prevents a systematic
    # bias in the downstream Poisson loss.
    cell_sum = X_imputed_raw.sum(axis=1, keepdims=True)
    cell_sum = np.where(cell_sum == 0, min_libsize, cell_sum)
    scaling_factors = raw_libsize / cell_sum
    X_rescaled = X_imputed_raw * scaling_factors

    # Clip again (just in case) and return a dense numpy array.
    denoised_X = np.maximum(X_rescaled, 0.0)

    if verbose:
        print("[magic_denoise] finished – output shape:", denoised_X.shape)

    return denoised_X
