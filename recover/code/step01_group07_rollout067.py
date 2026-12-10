# -*- coding: utf-8 -*-
"""
magic_denoise
=============
A lightweight, MAGIC‑style diffusion denoiser for raw scRNA‑seq count
matrices.

The algorithm follows the proven “reversed‑normalisation” recipe that
works best for the Poisson evaluation metric:

1.  √‑transform (variance stabilisation)
2.  Row‑wise library‑size normalisation (sum = 1)
3.  Build a k‑NN affinity graph (PCA‑reduced, optional low‑rank)
4.  Diffuse the normalised √‑data (ensemble of 1…t steps)
5.  Undo the √‑transform **with the correct libsize² factor**
6.  Optional soft‑thresholding & non‑negative clipping

The function is fully self‑contained and only relies on:
``numpy``, ``scipy``, ``scikit‑learn``, ``scprep``, ``graphtools`` and
``scanpy`` – exactly the libraries allowed by the competition.
"""

from __future__ import annotations

import numbers
from typing import Any, Optional

import numpy as np
import scipy.sparse as sp

import scprep
import scprep.normalize
import scprep.utils
import graphtools

# ----------------------------------------------------------------------
# Helper utilities (top‑level – no closures)
# ----------------------------------------------------------------------


def _sqrt_transform(X):
    """Apply element‑wise sqrt to a dense or CSR/CSC sparse matrix."""
    if sp.issparse(X):
        # keep sparsity – only non‑zero entries are transformed
        X = X.astype(np.float64, copy=True)
        X.data = np.sqrt(X.data)
        return X
    else:
        return np.sqrt(X.astype(np.float64, copy=False))


def _row_normalize(X, target_sum=1.0):
    """
    Row‑wise normalisation to the given target sum.
    Works for dense ``np.ndarray`` and ``scipy.sparse`` CSR/CSC matrices.
    """
    if sp.issparse(X):
        # compute row sums (as float64)
        row_sums = np.asarray(X.sum(axis=1)).ravel()
        # avoid division by zero – rows that sum to zero stay zero
        scale = np.divide(
            target_sum,
            row_sums,
            out=np.zeros_like(row_sums),
            where=row_sums != 0,
        )
        D = sp.diags(scale, offsets=0, format="csr")
        return D.dot(X)
    else:
        row_sums = X.sum(axis=1, keepdims=True)
        # safe division
        scale = np.divide(
            target_sum,
            row_sums,
            out=np.zeros_like(row_sums),
            where=row_sums != 0,
        )
        return X * scale


def _ensure_row_stochastic(M):
    """
    Force a dense matrix to be row‑stochastic (rows sum to 1).
    Small numerical drifts are corrected – this is especially useful
    after low‑rank diffusion where the stochastic property can be lost.
    """
    row_sums = M.sum(axis=1, keepdims=True)
    # guard against zero rows (should not happen but be safe)
    row_sums[row_sums == 0] = 1.0
    return M / row_sums


def _apply_libsize_correction(X_sqrt_norm, libsize):
    """
    Undo the sqrt‑transform and library‑size normalisation.
    The correct inverse is (X_sqrt_norm ** 2) * (libsize ** 2) (per‑cell).
    """
    # square back to the count space (still normalised)
    X_counts = np.square(X_sqrt_norm)
    # multiply each row by libsize²
    libsize_sq = np.square(libsize)
    return X_counts * libsize_sq[:, None]


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    verbose: bool = False,
    ensemble: bool = True,
    threshold: float = 0.0,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense ``np.ndarray`` or sparse ``csr/csc``).
    knn : int, default 10
        Number of neighbours for the k‑NN graph.
    t : int, default 2
        Maximum diffusion steps. If ``ensemble=True``, the result is the
        average of the diffusions after 1 … t steps.
    n_pca : int, default 50
        Number of PCA components used inside the graph. If the gene
        dimension is smaller, PCA is skipped.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the low‑rank approximation (default) or the full
        data matrix for diffusion.
    decay : float, default 1.0
        Exponential decay for the affinity kernel.
    knn_max : int | None, default None
        Upper bound on the number of neighbours examined when building
        the graph (defaults to ``knn * 5``).
    random_state : int | None, default None
        Seed for stochastic parts of the graph construction.
    n_jobs : int, default 1
        Number of threads to use inside ``graphtools``.
    verbose : bool, default False
        Print basic diagnostics.
    ensemble : bool, default True
        If True, average the diffused matrices for 1 … t steps.
    threshold : float, default 0.0
        Soft‑threshold applied after the inverse transform; values below
        ``threshold`` are set to zero.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix – same shape as the input.
    """
    # ------------------------------------------------------------------
    # 0. Basic sanity checks
    # ------------------------------------------------------------------
    if t < 1:
        raise ValueError("`t` must be >= 1")
    if solver not in {"approximate", "exact"}:
        raise ValueError("`solver` must be \"approximate\" or \"exact\"")
    if not isinstance(ensemble, bool):
        raise ValueError("`ensemble` must be a bool")
    if knn <= 0:
        raise ValueError("`knn` must be a positive integer")
    if knn_max is None:
        knn_max = knn * 5

    # ------------------------------------------------------------------
    # 1. Variance‑stabilising √‑transform (preserve sparsity when possible)
    # ------------------------------------------------------------------
    X_sqrt = _sqrt_transform(X)                     # shape (cells, genes)

    # ------------------------------------------------------------------
    # 2. Row‑wise library‑size normalisation (sum = 1) – keep the
    #    original √‑library sizes for the inverse transform.
    # ------------------------------------------------------------------
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )  # X_norm rows sum to 1, libsize = Σ √counts per cell

    # ------------------------------------------------------------------
    # 3. Build the k‑NN affinity graph (graphtools handles PCA internally)
    # ------------------------------------------------------------------
    pca_dim = n_pca if X_norm.shape[1] > n_pca else None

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

    diff_op = graph.diff_op  # (n_cells, n_cells) sparse row‑stochastic matrix

    # ------------------------------------------------------------------
    # 4. Choose which representation is diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_to_diffuse = graph.data_nu          # low‑rank representation
    else:
        data_to_diffuse = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5. Diffusion (ensemble = average of steps 1 … t)
    # ------------------------------------------------------------------
    if ensemble:
        cur = diff_op @ data_to_diffuse                # step 1
        imputed_sum = cur.copy()
        for step in range(2, t + 1):
            cur = diff_op @ cur
            imputed_sum += cur
        data_imputed = imputed_sum / float(t)
    else:
        cur = data_to_diffuse
        for _ in range(t):
            cur = diff_op @ cur
        data_imputed = cur

    # ``data_imputed`` is still in the √‑normalised space.

    # ------------------------------------------------------------------
    # 6. (Optional) Re‑enforce strict row‑stochasticity – helps when
    #    the low‑rank approximation introduces small drift.
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = _ensure_row_stochastic(data_imputed)

    # ------------------------------------------------------------------
    # 7. Inverse low‑rank transform (if we used the approximate solver)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # Convert to a dense ``np.ndarray`` for the remaining steps.
    data_imputed = scprep.utils.toarray(data_imputed)

    # ------------------------------------------------------------------
    # 8. Undo the √‑transform *and* the library‑size normalisation.
    #    The correct inverse multiplies by libsize².
    # ------------------------------------------------------------------
    data_imputed = _apply_libsize_correction(data_imputed, libsize)

    # ------------------------------------------------------------------
    # 9. Numerical sanity – clip tiny negatives and optional soft‑threshold
    # ------------------------------------------------------------------
    np.maximum(data_imputed, 0.0, out=data_imputed)   # avoid -0 due to rounding

    if threshold > 0.0:
        data_imputed[data_imputed < threshold] = 0.0

    # ------------------------------------------------------------------
    # 10. Verbose diagnostics (if requested)
    # ------------------------------------------------------------------
    if verbose:
        n_cells, n_genes = X.shape
        print("[magic_denoise] input shape          :", (n_cells, n_genes))
        print("[magic_denoise] sqrt‑transform sum   :", X_sqrt.sum())
        print("[magic_denoise] row‑norm sum (post‑norm):", X_norm.sum())
        print("[magic_denoise] graph vertices/n_features:", graph.n_vertices, graph.n_features)
        print("[magic_denoise] diffusion operator density:",
              diff_op.nnz / (diff_op.shape[0] * diff_op.shape[1]))
        print("[magic_denoise] post‑diffusion sum   :", data_imputed.sum())
        print("[magic_denoise] final min/max       :", data_imputed.min(), data_imputed.max())

    return data_imputed
