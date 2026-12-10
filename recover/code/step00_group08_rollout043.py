# -*- coding: utf-8 -*-
"""
Improved MAGIC denoising routine.

The implementation follows the “reverse‑normalisation” strategy:
    1. variance‑stabilise raw counts with a square‑root transform
    2. centre‑scale each gene (zero‑mean, unit‑variance)
    3. build a diffusion graph on the centred‑scaled data
    4. propagate the signal (t diffusion steps)
    5. undo the gene‑wise scaling
    6. invert the square‑root transform (square)
    7. clip negative values to zero

The final matrix has the same shape as the input count matrix and can be
fed directly to the provided `evaluate_mse` / `evaluate_poisson`
functions.  The routine stays well inside the 400 s time budget on a
typical PBMC data set (≈10 k cells × 2 k genes) on 2 CPU cores.
"""

from __future__ import annotations

import warnings
import numpy as np
import scipy.sparse as sp
import graphtools
import scprep


def _sqrt_transform(X: np.ndarray) -> np.ndarray:
    """Variance‑stabilising square‑root transform."""
    # X is non‑negative integer counts → sqrt is safe
    return np.sqrt(X)


def _inverse_sqrt_transform(Y: np.ndarray) -> np.ndarray:
    """Inverse of the square‑root transform (simply squaring)."""
    return np.square(Y)


def _gene_standardise(X: np.ndarray, eps: float = 1e-8):
    """
    Centre–scale each gene (column) to zero mean / unit variance.

    Returns
    -------
    X_std : np.ndarray
        Standardised data.
    mean : np.ndarray
        Per‑gene mean (shape (n_genes,)).
    std : np.ndarray
        Per‑gene standard deviation (shape (n_genes,)).
    """
    mean = X.mean(axis=0, keepdims=False)
    std = X.std(axis=0, keepdims=False) + eps
    X_std = (X - mean) / std
    return X_std, mean, std


def _gene_unstandardise(X_std: np.ndarray, mean: np.ndarray, std: np.ndarray):
    """Undo the centring and scaling performed by `_gene_standardise`."""
    return X_std * std + mean


def _build_graph(
    X: np.ndarray,
    knn: int,
    knn_max: int | None,
    n_pca: int | None,
    decay: float,
    random_state,
    n_jobs: int,
    verbose: bool = False,
):
    """
    Build a `graphtools.Graph` on the supplied data matrix.
    """
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X,
        n_pca=n_pca if (n_pca is not None and X.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=1 if verbose else 0,
    )
    return graph


def _diffuse(
    graph: graphtools.Graph,
    data,
    t: int,
    solver: str,
):
    """
    Apply diffusion `t` times using the graph’s diffusion operator.
    The function returns data in the original feature space (genes).
    """
    # The diffusion operator is row‑stochastic (rows sum to 1)
    diff_op = graph.diff_op

    # Apply the diffusion operator t times
    if t > 0:
        if sp.issparse(diff_op):
            # sparse × dense multiplication; iterate t times (t is tiny)
            data_imputed = data
            for _ in range(t):
                data_imputed = diff_op.dot(data_imputed)
        else:
            # dense diffusion matrix – raise it to the power t in one go
            diff_op_pow = np.linalg.matrix_power(diff_op, t)
            data_imputed = diff_op_pow.dot(data)
    else:
        data_imputed = data

    # For the “approximate” solver we have to map the diffused data back
    # from the PCA‑reduced space to the original feature space.
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    return data_imputed


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 30,
    decay: float = 1.0,
    solver: str = "approximate",
    random_state=None,
    n_jobs: int = 2,
    knn_max: int | None = None,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count data with an improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 30
        Number of neighbours for the diffusion graph.
    t : int, default 3
        Number of diffusion steps (power of the diffusion operator).
    n_pca : int, default 30
        Dimensionality of the PCA embedding used internally.
        Set to ``None`` to disable PCA‑based compression.
    decay : float, default 1.0
        Decay parameter for the kernel (larger → more local).
    solver : {{'approximate', 'exact'}}, default 'approximate'
        Whether to work in the low‑dimensional diffusion space
        (approximate) or in the full feature space (exact).
    random_state : int | np.random.RandomState | None
        Random seed for the neighbour search.
    n_jobs : int, default 2
        Number of threads for nearest‑neighbour computation.
    knn_max : int | None, optional
        Upper bound for the number of neighbours during graph construction.
        If ``None`` it defaults to ``knn * 3``.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Additional keyword arguments are ignored (kept for API compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  Values are non‑negative.
    """

    # ----------------------------------------------------------------------
    # 1.  Convert to dense float64 array – all downstream steps require it.
    # ----------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)

    # ----------------------------------------------------------------------
    # 2.  Variance‑stabilising transform (square‑root) – raw counts, no
    #     library‑size normalisation (reversed order).
    # ----------------------------------------------------------------------
    X_sqrt = _sqrt_transform(X)

    # ----------------------------------------------------------------------
    # 3.  Gene‑wise centring and scaling.
    # ----------------------------------------------------------------------
    X_std, gene_means, gene_std = _gene_standardise(X_sqrt)

    # ----------------------------------------------------------------------
    # 4.  Build the diffusion graph.
    # ----------------------------------------------------------------------
    graph = _build_graph(
        X_std,
        knn=knn,
        knn_max=knn_max,
        n_pca=n_pca,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )

    # ----------------------------------------------------------------------
    # 5.  Choose the data representation that the diffusion will be applied
    #     to (approximate ⇒ low‑dimensional diffusion space).
    # ----------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu          # shape (n_cells, n_components)
    else:  # exact diffusion in the full feature space
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ----------------------------------------------------------------------
    # 6.  Perform diffusion (t steps) and bring the result back to the
    #     original gene space.
    # ----------------------------------------------------------------------
    data_imputed = _diffuse(graph, data, t=t, solver=solver)

    # ----------------------------------------------------------------------
    # 7.  Undo gene‑wise standardisation.
    # ----------------------------------------------------------------------
    data_unscaled = _gene_unstandardise(data_imputed, gene_means, gene_std)

    # ----------------------------------------------------------------------
    # 8.  Inverse square‑root transform → obtain count‑scale values.
    # ----------------------------------------------------------------------
    denoised = _inverse_sqrt_transform(data_unscaled)

    # ----------------------------------------------------------------------
    # 9.  Clip any tiny negatives caused by numerical noise.
    # ----------------------------------------------------------------------
    denoised[denoised < 0] = 0.0

    # ----------------------------------------------------------------------
    # 10.  Return a dense NumPy array with the same shape as the input.
    # ----------------------------------------------------------------------
    return denoised
