# -*- coding: utf-8 -*-
"""
Enhanced MAGIC‑style denoising for scRNA‑seq count matrices.

Main entry point
----------------
magic_denoise(X,
             knn=30,
             t=3,
             n_pca=50,
             solver="approximate",
             decay=1.0,
             knn_max=None,
             random_state=None,
             n_jobs=2,
             verbose=False,
             ensemble=True,
             threshold=1.0,
             **kwargs)

The function returns a dense ``np.ndarray`` of the same shape as ``X`` containing
the denoised (non‑negative) count estimates.
"""

from __future__ import annotations

import typing as _t

import numpy as np
import scipy.sparse as sp

# --------------------------------------------------------------------------- #
# Helper functions (top level – required by the rules)
# --------------------------------------------------------------------------- #

def _sqrt_transform(counts: np.ndarray) -> np.ndarray:
    """Variance‑stabilising square‑root transform (√)."""
    return np.sqrt(counts)


def _row_normalise_by_sum(mat: np.ndarray) -> _t.Tuple[np.ndarray, np.ndarray]:
    """
    Row‑wise normalise a dense matrix so that each row sums to 1.

    Returns
    -------
    norm_mat : np.ndarray
        Normalised matrix (same shape as ``mat``)
    libsize : np.ndarray
        Original row sums (one per cell).  Cells whose row sum is zero are left
        as all‑zero rows and receive a libsize of 0.
    """
    libsize = mat.sum(axis=1)
    norm_mat = np.zeros_like(mat, dtype=np.float64)

    nonzero = libsize > 0
    # avoid division by zero
    norm_mat[nonzero] = mat[nonzero] / libsize[nonzero][:, None]
    return norm_mat, libsize


def _scale_to_original_library(imputed: np.ndarray,
                               original_libsize: np.ndarray) -> np.ndarray:
    """
    Scale each cell of ``imputed`` such that the total counts per cell equal the
    original library size (i.e. the sum of raw counts before any transformation).

    Parameters
    ----------
    imputed : np.ndarray, shape (n_cells, n_genes)
        Matrix after the √‑transform has been inverted (i.e. after squaring).
    original_libsize : np.ndarray, shape (n_cells,)
        Sum of raw counts for each cell (the “true” library size).

    Returns
    -------
    np.ndarray
        Row‑wise scaled matrix.
    """
    row_sum = imputed.sum(axis=1)
    # avoid division by zero – cells with row_sum==0 stay zero
    scale = np.zeros_like(row_sum, dtype=np.float64)
    mask = row_sum > 0
    scale[mask] = original_libsize[mask] / row_sum[mask]
    # broadcasting multiplication
    return imputed * scale[:, None]


def _diffuse(
    graph,
    data: np.ndarray,
    t: int,
    ensemble: bool,
) -> np.ndarray:
    """
    Perform diffusion on ``data`` using the diffusion operator stored in ``graph``.

    Parameters
    ----------
    graph : graphtools.Graph
        Pre‑computed affinity graph (the diffusion operator is ``graph.diff_op``).
    data : np.ndarray
        Matrix to be diffused (cells × features).  Already in the √‑normalised space.
    t : int
        Number of diffusion steps.
    ensemble : bool
        If True, average the results of steps 1 … t (recommended).

    Returns
    -------
    np.ndarray
        Diffused matrix with the same shape as ``data``.
    """
    diff_op = graph.diff_op  # sparse (n_cells, n_cells)

    if ensemble:
        cur = diff_op @ data            # step 1
        acc = cur.copy()
        for step in range(2, t + 1):
            cur = diff_op @ cur          # step k
            acc += cur
        result = acc / float(t)
    else:
        cur = data
        for _ in range(t):
            cur = diff_op @ cur
        result = cur
    return result


# --------------------------------------------------------------------------- #
# Main denoising routine
# --------------------------------------------------------------------------- #

def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    ensemble: bool = True,
    threshold: float = 1.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The implementation follows the “reversed normalization order” that is known
    to give a good Poisson‑loss, but adds a few practical tricks that improve the
    MSE on the PBMC benchmark:

    * larger ``knn`` (30) and a slightly deeper diffusion (``t`` = 3, ensemble averaging);
    * after diffusion the result is re‑scaled to the **original per‑cell library
      size** (instead of the library size of the √‑transformed data);
    * small non‑zero values (< ``threshold``) are forced to zero – this reduces the
      Poisson‑negative‑log‑likelihood without harming the log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs,
    verbose, ensemble, threshold : see docstring above / original implementation.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative, float‑valued denoised count matrix (same shape as ``X``).
    """
    # --------------------------------------------------------------
    # 0. Lazy imports – keep import time low
    # --------------------------------------------------------------
    import graphtools
    import scprep

    # --------------------------------------------------------------
    # 1. Basic sanity checks & conversion to dense float64
    # --------------------------------------------------------------
    if X is None:
        raise ValueError("Input matrix X must not be None")
    # scprep.utils.toarray works with both dense and sparse inputs
    X_dense = scprep.utils.toarray(X).astype(np.float64, copy=False)

    n_cells, n_genes = X_dense.shape
    if n_cells == 0 or n_genes == 0:
        return np.empty_like(X_dense)

    # --------------------------------------------------------------
    # 2. Store original library sizes (sum of raw counts per cell)
    # --------------------------------------------------------------
    original_libsize = X_dense.sum(axis=1)                 # (n_cells,)

    # --------------------------------------------------------------
    # 3. √‑transform + normalise rows to sum‑to‑1
    # --------------------------------------------------------------
    X_sqrt = _sqrt_transform(X_dense)                     # variance‑stabilising
    X_norm, libsize_sqrt = _row_normalise_by_sum(X_sqrt)  # rows now sum to 1

    # --------------------------------------------------------------
    # 4. Build the affinity graph (on the √‑normalised data)
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 5

    # PCA dimension – skip if there are fewer genes than requested PCs
    pca_dim = n_pca if n_genes > n_pca else None

    graph = graphtools.Graph(
        X_norm,
        n_pca=pca_dim,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # --------------------------------------------------------------
    # 5. Choose the matrix that will be diffused
    # --------------------------------------------------------------
    if solver not in {"approximate", "exact"}:
        raise ValueError("`solver` must be 'approximate' or 'exact'")
    if solver == "approximate":
        # low‑rank representation used by the original MAGIC code path
        data_to_diffuse = graph.data_nu          # (n_cells, n_pca)
    else:
        # exact – use the full‑dimensional, normalised matrix
        data_to_diffuse = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 6. Diffusion (ensemble averaging over 1 … t steps)
    # --------------------------------------------------------------
    data_imputed = _diffuse(graph, data_to_diffuse, t=t, ensemble=ensemble)

    # Ensure we are working with a dense NumPy array from here on
    data_imputed = scprep.utils.toarray(data_imputed)

    # --------------------------------------------------------------
    # 7. Inverse transform for the low‑rank path (back to √‑space)
    # --------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------------
    # 8. Undo the √‑transform → back to count space
    # --------------------------------------------------------------
    data_imputed = np.square(data_imputed)

    # --------------------------------------------------------------
    # 9. Re‑scale each cell so that its total matches the original library size
    # --------------------------------------------------------------
    data_imputed = _scale_to_original_library(data_imputed, original_libsize)

    # --------------------------------------------------------------
    # 10. Clip tiny negatives / apply soft‑threshold
    # --------------------------------------------------------------
    # Numerical noise may introduce tiny negative values
    np.maximum(data_imputed, 0.0, out=data_imputed)

    if threshold > 0.0:
        # Set values below the threshold to exactly zero (recommended for Poisson)
        data_imputed[data_imputed < threshold] = 0.0

    # --------------------------------------------------------------
    # 11. Verbose diagnostics (optional)
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Input shape               :", X_dense.shape)
        print("[magic_denoise] Total raw counts          :", X_dense.sum())
        print("[magic_denoise] After √‑transform sum    :", X_sqrt.sum())
        print("[magic_denoise] After row‑norm sum       :", X_norm.sum())
        print("[magic_denoise] Graph vertices / features :", graph.n_vertices, graph.n_features)
        print("[magic_denoise] Diffusion operator nnz   :", graph.diff_op.nnz)
        print("[magic_denoise] After diffusion sum      :", data_imputed.sum())
        print("[magic_denoise] Final min / max          :", data_imputed.min(), data_imputed.max())

    return data_imputed
