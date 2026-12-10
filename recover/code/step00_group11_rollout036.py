# -*- coding: utf-8 -*-
"""
A fast, high‑performance implementation of the MAGIC denoiser that
* denoises raw counts first (no per‑cell library‑size normalisation before diffusion)
* uses an Anscombe‐type variance‑stabilising transform (sqrt(x+3/8))
* rescales each cell back to its original library size after diffusion
* respects the Poisson constraint by construction

The function follows the required signature `magic_denoise(X, **kwargs)` and
exposes the most useful hyper‑parameters via ``kwargs``.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep


def _anscombe_transform(x: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data."""
    # 3/8 ≈ 0.375  (standard constant)
    return np.sqrt(x + 0.375)


def _inverse_anscombe(y: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform (biased‑corrected)."""
    # y may be slightly negative because of numerical noise – clip first
    y = np.maximum(y, 0.0)
    x = np.square(y) - 0.375
    return np.maximum(x, 0.0)


def _scale_to_library(
    mat: np.ndarray,
    target_libsizes: np.ndarray,
) -> np.ndarray:
    """
    Rescale each cell (row) of ``mat`` so that its sum equals the
    corresponding entry in ``target_libsizes``.
    """
    # Current per‑cell sums (may be zero for pathological rows)
    cur_sums = mat.sum(axis=1)
    # Avoid division by zero – rows that sum to zero stay zero
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.divide(
            target_libsizes,
            cur_sums,
            out=np.zeros_like(target_libsizes, dtype=np.float64),
            where=cur_sums != 0,
        )
    # Broadcast the scaling factor over columns
    return mat * scale[:, None]


def magic_denoise(X, **kwargs):
    """
    Denoise a raw count matrix `X` (cells × genes) with a MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    Keyword arguments (all optional)
    --------------------------------
    knn : int, default 15
        Number of nearest neighbours for the graph.
    knn_max : int or None, default None (knn*3)
        Upper bound on the number of neighbours during graph construction.
    t : int, default 3
        Number of diffusion steps (graph diffusion power).
    n_pca : int, default 50
        Dimensionality of the PCA sub‑space used by ``graphtools``.
        If the gene dimension is smaller than ``n_pca`` the argument is ignored.
    solver : {"approximate", "exact"}, default "approximate"
        ``"approximate"`` uses the Nyström approximation (fast, low‑memory);
        ``"exact"`` uses the full data matrix.
    decay : float, default 1.0
        Diffusion kernel decay (exponential factor). 1.0 corresponds to the
        standard Gaussian kernel.
    random_state : int or None, default None
        Seed for any random component of the graph construction.
    n_jobs : int, default 2
        Number of threads used by ``graphtools``.
    verbose : bool, default False
        Print diagnostic information.
    transform : {"anscombe", "sqrt"}, default "anscombe"
        Variance‑stabilising transform applied before diffusion.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The matrix is already scaled back to
        the original per‑cell library sizes, ready for downstream evaluation.
    """
    # ----------------------------------------------------------------------
    # 1.  Parse hyper‑parameters
    # ----------------------------------------------------------------------
    knn = kwargs.get("knn", 15)
    knn_max = kwargs.get("knn_max")
    t = kwargs.get("t", 3)
    n_pca = kwargs.get("n_pca", 50)
    solver = kwargs.get("solver", "approximate")
    decay = kwargs.get("decay", 1.0)
    random_state = kwargs.get("random_state")
    n_jobs = kwargs.get("n_jobs", 2)
    verbose = kwargs.get("verbose", False)
    transform = kwargs.get("transform", "anscombe")  # "sqrt" also allowed

    # ----------------------------------------------------------------------
    # 2.  Convert to dense float64 matrix and keep original library sizes
    # ----------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    # Original per‑cell library sizes (sum of raw counts)
    libsize_raw = X.sum(axis=1)

    # ----------------------------------------------------------------------
    # 3.  Variance‑stabilising transform (Anscombe or simple sqrt)
    # ----------------------------------------------------------------------
    if transform == "anscombe":
        X_tf = _anscombe_transform(X)
    else:  # fallback to plain sqrt
        X_tf = np.sqrt(X)

    # ----------------------------------------------------------------------
    # 4.  Build the diffusion graph on the *transformed* matrix
    # ----------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_tf,
        n_pca=n_pca if X_tf.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,  # internal graph verbose mode (keep silent)
    )

    # ----------------------------------------------------------------------
    # 5.  Choose the matrix that will be diffused
    # ----------------------------------------------------------------------
    if solver == "approximate":
        # Nyström approximation – much faster on large data sets
        data = graph.data_nu
    else:
        # Exact diffusion on the (possibly PCA‑reduced) data matrix
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ----------------------------------------------------------------------
    # 6.  Diffuse for ``t`` steps
    # ----------------------------------------------------------------------
    diff_op = graph.diff_op          # shape (n_cells, n_cells), sparse
    data_imputed = scprep.utils.toarray(data)

    if verbose:
        print("[magic_denoise] diffusion steps:", t)

    for _ in range(t):
        # Sparse @ dense multiplication – efficient and keeps data dense
        data_imputed = diff_op.dot(data_imputed)

    # ----------------------------------------------------------------------
    # 7.  (Optional) map back from the Nyström sub‑space to the original space
    # ----------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ----------------------------------------------------------------------
    # 8.  Inverse variance‑stabilising transform (square or inverse Anscombe)
    # ----------------------------------------------------------------------
    if transform == "anscombe":
        data_imputed = _inverse_anscombe(data_imputed)
    else:
        data_imputed = np.square(data_imputed)

    # Numerical safety – enforce non‑negative values
    np.maximum(data_imputed, 0.0, out=data_imputed)

    # ----------------------------------------------------------------------
    # 9.  Rescale each cell back to its original library size
    # ----------------------------------------------------------------------
    data_imputed = _scale_to_library(data_imputed, libsize_raw)

    # ----------------------------------------------------------------------
    # 10. Return the denoised matrix (float64, same shape as input)
    # ----------------------------------------------------------------------
    return data_imputed
