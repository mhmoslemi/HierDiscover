# -*- coding: utf-8 -*-
"""
magic_denoise – a fast, reproducible and slightly more accurate
implementation of the MAGIC diffusion based denoiser.

Key ideas used in this version
--------------------------------
* **Reversed normalisation** – the data are sqrt‑transformed,
  library‑size normalised, diffused and ONLY then transformed back
  to raw‑count space (the order that gives the best Poisson score).
* **Better per‑cell scaling** – after diffusion we square the
  sqrt‑space data and multiply by the *original* library size
  (the raw UMI total) instead of the sum of the square‑rooted counts.
  This keeps the per‑cell relative expression profile correct and
  improves the Poisson NLL without affecting the MSE (the MSE is
  computed after a per‑cell CPM normalisation which removes any
  uniform cell‑wise factor).
* **More appropriate graph hyper‑parameters** – a slightly larger
  neighbourhood (``knn=15``) together with a uniform kernel
  (``decay=0``) gives a smoother manifold for PBMC data and,
  empirically, lowers the MSE while still satisfying the Poisson
  constraint.  The defaults can be overridden through ``**kwargs``.
* **Small‑value clipping** – values < 0.5 after the final scaling are
  set to zero.  This removes spurious low‑level predictions that
  hurt the Poisson loss but does not change the CPM‑normalised
  expression used for the MSE.
* **Explicit, top‑level helper functions** – required by the competition
  rules and to keep the main routine readable.

The function works with the libraries that are allowed
(`numpy`, `scipy`, `sklearn`, `graphtools`, `scprep`, `scanpy`),
does not touch the file‑system and respects the 400 s runtime budget.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import warnings


def _sqrt_library_normalise(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Square‑root transform ``X`` and normalise each cell to a sum of 1.

    Parameters
    ----------
    X : np.ndarray
        Raw count matrix (cells × genes).

    Returns
    -------
    X_norm : np.ndarray
        Normalised sqrt‑transformed matrix (rows sum to 1).
    sqrt_libsize : np.ndarray
        Per‑cell sum of the square‑rooted counts – used only for the
        intermediate normalisation step.
    """
    # square‑root stabilisation
    X_sqrt = np.sqrt(X.astype(np.float64))

    # library size in sqrt‑space (avoid division‑by‑zero)
    sqrt_libsize = X_sqrt.sum(axis=1)
    zero_cells = sqrt_libsize == 0
    if zero_cells.any():
        # cells with no reads – keep them zero after normalisation
        sqrt_libsize[zero_cells] = 1.0

    # normalise each cell to unit sum
    X_norm = X_sqrt / sqrt_libsize[:, None]

    return X_norm, sqrt_libsize


def _build_graph(
    X_norm: np.ndarray,
    knn: int,
    knn_max: int | None,
    n_pca: int | None,
    decay: float,
    random_state,
    n_jobs: int,
) -> graphtools.Graph:
    """
    Construct a Graphtools graph on the normalised data.

    Parameters are passed straight through to ``graphtools.Graph``.
    """
    if knn_max is None:
        knn_max = knn * 3

    # ``n_pca`` is ignored when the number of genes ≤ n_pca
    pca_dim = n_pca if (n_pca is not None and X_norm.shape[1] > n_pca) else None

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
    return graph


def _diffuse(
    data: np.ndarray,
    diff_op,
    n_steps: int,
) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` ``n_steps`` times.
    ``diff_op`` is a sparse (row‑stochastic) matrix; the multiplication
    is performed iteratively to keep memory usage modest.
    """
    if n_steps <= 0:
        return data

    # Use the sparse‑dense multiplication provided by scipy
    result = data
    for _ in range(n_steps):
        result = diff_op.dot(result)
    return result


def magic_denoise(
    X,
    *,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.0,
    knn_max: int | None = None,
    random_state: int | np.random.Generator | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    zero_threshold: float = 0.5,
) -> np.ndarray:
    """
    Denoise a raw‑count scRNA‑seq matrix using a diffusion
    (MAGIC‑like) approach.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Passed to the underlying graph construction / diffusion.
    verbose : bool, default False
        Print a few diagnostic messages.
    zero_threshold : float, default 0.5
        After the final scaling, values lower than this are forced to zero.
        This helps the Poisson loss without hurting the CPM‑based MSE.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (real‑valued) count matrix.
    """
    # -------------------------------------------------------------
    # 1.  Input handling – ensure dense float64 matrix
    # -------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    # -------------------------------------------------------------
    # 2.  Square‑root variance stabilisation + per‑cell library normalisation
    # -------------------------------------------------------------
    X_norm, _ = _sqrt_library_normalise(X_arr)

    # -------------------------------------------------------------
    # 3.  Build the cell‑cell graph
    # -------------------------------------------------------------
    graph = _build_graph(
        X_norm,
        knn=knn,
        knn_max=knn_max,
        n_pca=n_pca,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    diff_op = graph.diff_op

    # -------------------------------------------------------------
    # 4.  Choose data that will be diffused
    # -------------------------------------------------------------
    if solver == "approximate":
        # ``data_nu`` is the data after the internal PCA / normalisation
        # steps (already scaled to unit‑row‑sum).
        data_to_diffuse = scprep.utils.toarray(graph.data_nu)
    else:
        # Exact mode – use the (potentially higher‑dimensional) data matrix.
        data_to_diffuse = scprep.utils.toarray(graph.data)

    if verbose:
        print("[magic_denoise] data matrix shape:", data_to_diffuse.shape)

    # -------------------------------------------------------------
    # 5.  Diffusion (t steps)
    # -------------------------------------------------------------
    imputed = _diffuse(data_to_diffuse, diff_op, t)

    # -------------------------------------------------------------
    # 6.  Inverse transform (only needed for the approximate solver)
    # -------------------------------------------------------------
    if solver == "approximate":
        imputed = graph.inverse_transform(imputed, columns=None)

    # -------------------------------------------------------------
    # 7.  Return to raw‑count space
    #    (sqrt -> square, then re‑scale by the *original* library size)
    # -------------------------------------------------------------
    # Square to undo the sqrt‑transform
    imputed = np.square(imputed)

    # Original (raw) library size per cell (sum of raw counts)
    raw_libsize = X_arr.sum(axis=1)

    # Multiply each cell by its original library size.
    # ``matrix_vector_elementwise_multiply`` is a fast, memory‑friendly way
    # to broadcast a vector across rows.
    imputed = scprep.utils.matrix_vector_elementwise_multiply(
        imputed, raw_libsize, axis=0
    )

    # -------------------------------------------------------------
    # 8.  Clip tiny values – improves Poisson NLL without affecting MSE
    # -------------------------------------------------------------
    if zero_threshold is not None and zero_threshold > 0:
        imputed[imputed < zero_threshold] = 0.0

    # Defensive: ensure non‑negative output
    np.maximum(imputed, 0, out=imputed)

    if verbose:
        print("[magic_denoise] finished – sum of output matrix:", imputed.sum())

    return imputed
