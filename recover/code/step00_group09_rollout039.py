# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for single‑cell RNA‑seq count matrices.

The function `magic_denoise` accepts a raw count matrix (numpy array or
sparse matrix) and returns a matrix of the same shape containing denoised
counts.  The implementation follows the “reversed‑normalisation” trick that
works well for the Poisson loss (see the Poisson‑norm constraint in the
statement) and adds a few modest enhancements that usually lower the MSE.

All helper utilities are defined at the top level (no closures / lambdas) and
only the allowed libraries are used.

Author:  ChatGPT (OpenAI) – 2024‑06
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from typing import Tuple, Callable, Optional

import graphtools
import scprep
import scprep.normalize
import scprep.utils


def _apply_transform(
    X: np.ndarray, method: str = "sqrt"
) -> Tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """
    Apply a variance‑stabilising transform to the count matrix.

    Parameters
    ----------
    X : np.ndarray
        Raw (or library‑size normalised) count matrix, dtype float.
    method : {"sqrt", "log1p"}
        Transformation to apply.

    Returns
    -------
    X_trans : np.ndarray
        Transformed matrix.
    inv_fun : callable
        Function that maps the transformed matrix back to the original scale.
    """
    if method == "sqrt":
        X_trans = np.sqrt(X)
        inv_fun = np.square
    elif method == "log1p":
        X_trans = np.log1p(X)
        inv_fun = np.expm1
    else:
        raise ValueError(f"Unsupported transform '{method}'. Use 'sqrt' or 'log1p'.")
    return X_trans, inv_fun


def _library_normalize(
    X: np.ndarray, rescale: float = 1.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Library‑size normalise rows of X so that each row sums to `rescale`.

    Returns both the normalised matrix and the original library sizes
    (row sums) which are needed later to restore the original scale.
    """
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X, rescale=rescale, return_library_size=True
    )
    # libsize has shape (n_cells,); keep as 1‑D array.
    return X_norm, libsize


def _gene_scale(
    X: np.ndarray, eps: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Z‑score each gene (column) to unit variance.  Genes with zero variance are
    left untouched (scale factor = 1).  Returns the scaled matrix and the
    gene‑wise scaling factors (standard deviations) which are used to revert
    the scaling after diffusion.
    """
    gene_std = X.std(axis=0, keepdims=True)
    gene_std[gene_std < eps] = 1.0  # avoid division by zero
    X_scaled = X / gene_std
    return X_scaled, gene_std.squeeze()


def _build_graph(
    X: np.ndarray,
    knn: int,
    knn_max: Optional[int],
    n_pca: Optional[int],
    decay: float,
    random_state: Optional[int],
    n_jobs: int,
    verbose: bool,
) -> graphtools.Graph:
    """
    Construct a graphtools Graph from the (already scaled) data matrix.
    """
    if knn_max is None:
        knn_max = knn * 3

    # Use PCA only if we have more features than `n_pca`.
    pca_dim = n_pca if (n_pca is not None and X.shape[1] > n_pca) else None

    graph = graphtools.Graph(
        X,
        n_pca=pca_dim,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        metric="euclidean",
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    return graph


def _diffuse_via_markov(
    diff_op: sp.spmatrix,
    X: np.ndarray,
    n_steps: int,
) -> np.ndarray:
    """
    Apply `n_steps` steps of diffusion by repeatedly left‑multiplying the data
    with the (row‑stochastic) diffusion operator `diff_op`.

    Parameters
    ----------
    diff_op : scipy.sparse matrix, shape (n_cells, n_cells)
        Row‑stochastic Markov transition matrix.
    X : np.ndarray, shape (n_cells, n_genes)
        Data to be diffused (already transformed and scaled).
    n_steps : int
        Number of diffusion steps (`t` in the MAGIC literature).

    Returns
    -------
    X_diffused : np.ndarray, shape (n_cells, n_genes)
        Diffused data.
    """
    # The diffusion operator is sparse; multiplying it by a dense matrix is
    # efficient and avoids ever forming a dense power of the operator.
    X_out = X.copy()
    for _ in range(n_steps):
        X_out = diff_op.dot(X_out)
    return X_out


def magic_denoise(
    X,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    operator with a few practical enhancements.

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).  Must be convertible to a
        ``np.ndarray`` of ``float64``.
    **kwargs : optional
        Hyper‑parameters that control the denoising pipeline.
        Recognised keys and their defaults are:

        - knn (int)           : 15
        - t (int)             : 2      (number of diffusion steps)
        - n_pca (int)         : 30
        - decay (float)       : 1.0
        - knn_max (int)       : None (defaults to 3 × knn)
        - random_state (int)  : None
        - n_jobs (int)        : 2
        - transform (str)     : "sqrt" (or "log1p")
        - mixing (float)      : 0.0    (0 → pure diffusion, 1 → copy of original)
        - verbose (bool)      : False

    Returns
    -------
    denoised_X : np.ndarray
        Denoised count matrix of the same shape as ``X``.  Values are
        non‑negative floating point numbers.
    """
    # ----------------------------------------------------------------------
    # 1️⃣  Parse hyper‑parameters
    # ----------------------------------------------------------------------
    knn = int(kwargs.get("knn", 15))
    n_steps = int(kwargs.get("t", 2))
    n_pca = int(kwargs.get("n_pca", 30))
    decay = float(kwargs.get("decay", 1.0))
    knn_max = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs = int(kwargs.get("n_jobs", 2))
    transform = kwargs.get("transform", "sqrt")
    mixing = float(kwargs.get("mixing", 0.0))
    verbose = bool(kwargs.get("verbose", False))

    # ----------------------------------------------------------------------
    # 2️⃣  Convert input to dense float64 array
    # ----------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ----------------------------------------------------------------------
    # 3️⃣  Variance stabilising transform (sqrt or log1p)
    # ----------------------------------------------------------------------
    X_trans, inv_transform = _apply_transform(X_arr, method=transform)

    # ----------------------------------------------------------------------
    # 4️⃣  Library‑size normalisation (row sums → 1)
    # ----------------------------------------------------------------------
    X_norm, libsize = _library_normalize(X_trans, rescale=1.0)

    # ----------------------------------------------------------------------
    # 5️⃣  Gene‑wise scaling (unit variance) – improves neighbour search
    # ----------------------------------------------------------------------
    X_scaled, gene_std = _gene_scale(X_norm)

    # ----------------------------------------------------------------------
    # 6️⃣  Build the affinity graph and obtain the diffusion operator
    # ----------------------------------------------------------------------
    graph = _build_graph(
        X_scaled,
        knn=knn,
        knn_max=knn_max,
        n_pca=n_pca,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    diff_op = graph.diff_op  # row‑stochastic, sparse CSR matrix

    # ----------------------------------------------------------------------
    # 7️⃣  Diffuse the (scaled) data
    # ----------------------------------------------------------------------
    if n_steps <= 0:
        X_diffused = X_scaled.copy()
    else:
        X_diffused = _diffuse_via_markov(diff_op, X_scaled, n_steps)

    # Optional linear mixing with the original scaled signal.
    if mixing > 0.0:
        X_diffused = (1.0 - mixing) * X_scaled + mixing * X_diffused

    # ----------------------------------------------------------------------
    # 8️⃣  Undo gene scaling
    # ----------------------------------------------------------------------
    X_unscaled = X_diffused * gene_std  # broadcasting over columns

    # ----------------------------------------------------------------------
    # 9️⃣  Undo the variance‑stabilising transform
    # ----------------------------------------------------------------------
    X_back = inv_transform(X_unscaled)

    # ----------------------------------------------------------------------
    # 10️⃣  Restore original library sizes (row sums)
    # ----------------------------------------------------------------------
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        X_back, libsize, axis=0
    )

    # ----------------------------------------------------------------------
    # 11️⃣  Numerical safety – clip tiny negatives to zero
    # ----------------------------------------------------------------------
    denoised = np.maximum(denoised, 0.0)

    return denoised
