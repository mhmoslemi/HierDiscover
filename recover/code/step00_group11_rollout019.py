# -*- coding: utf-8 -*-
"""
magic_denoise – a lightweight MAGIC‑style denoiser with reversed
normalisation order.

The function follows the signature required by the competition and
accepts the same hyper‑parameters as the reference implementation.
"""
from __future__ import annotations

import numpy as np
import graphtools
import scprep
import warnings

# ----------------------------------------------------------------------
# Helper utilities (top‑level, no closures)
# ----------------------------------------------------------------------


def _scale_to_original_library(original_counts: np.ndarray,
                               denoised_counts: np.ndarray) -> np.ndarray:
    """
    Rescale each cell of `denoised_counts` so that its total equals the
    total of the corresponding cell in `original_counts`.

    Parameters
    ----------
    original_counts : np.ndarray, shape (n_cells, n_genes)
        The raw count matrix that was supplied to ``magic_denoise``.
    denoised_counts : np.ndarray, shape (n_cells, n_genes)
        Denoised matrix after the inverse log‑transform.

    Returns
    -------
    np.ndarray
        ``denoised_counts`` multiplied by a per‑cell scaling factor.
    """
    # total counts per cell (column‑wise sum → shape (n_cells, 1))
    orig_libsize = original_counts.sum(axis=1, keepdims=True)
    den_libsize = denoised_counts.sum(axis=1, keepdims=True)

    # avoid division by zero – if a cell became all zeros we keep zeros
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(den_libsize > 0,
                         orig_libsize / den_libsize,
                         0.0)

    return denoised_counts * scale


def _diffuse(data: np.ndarray,
             diff_op,
             n_steps: int) -> np.ndarray:
    """
    Apply the diffusion operator `diff_op` repeatedly `n_steps` times.
    The function works with dense or sparse ``diff_op`` (the latter is
    the default for graphtools).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Input matrix on which diffusion is performed.
    diff_op : scipy.sparse matrix or np.ndarray
        The (row‑stochastic) diffusion operator learned by Graph.
    n_steps : int
        Number of diffusion steps (``t`` in the original Magic paper).

    Returns
    -------
    np.ndarray
        Diffused matrix of the same shape as ``data``.
    """
    if n_steps <= 0:
        return data
    # Simple repeated multiplication – cheap for the small `t` values
    # used in the competition (t ≤ 5).  Using a loop avoids the large
    # dense matrix_power that would otherwise allocate O(N²) memory.
    res = data
    for _ in range(n_steps):
        # diff_op is usually scipy.sparse.csr_matrix; .dot works for both
        res = diff_op.dot(res)
    return res


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count data with a MAGIC‑style diffusion
    operator.

    The implementation follows the “reversed normalisation order”
    recommended in the competition notes:
    ``raw counts → log1p → diffusion → expm1 → per‑cell library‑size
    rescaling``.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).  The function
        converts it internally to ``np.float64``.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs,
    verbose : see the original Magic implementation – they are passed
        unchanged to ``graphtools.Graph``.
    **kwargs : dict
        Additional keyword arguments are ignored but accepted for
        compatibility with the competition harness.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still float – the evaluation code
        treats it as counts).  Values are non‑negative and each cell
        has the same library size as in the original input.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Prepare the data (dense float64, no early normalisation)
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)

    # Log‑transform (variance stabilising).  Adding 1 avoids log(0).
    X_log = np.log1p(X)

    # ------------------------------------------------------------------
    # 2️⃣  Build the diffusion graph on the transformed data
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # The Graph class automatically centres / scales each gene before
    # nearest‑neighbour search, so we do not need to do anything else.
    graph = graphtools.Graph(
        X_log,
        n_pca=n_pca if X_log.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op

    # ------------------------------------------------------------------
    # 3️⃣  Choose the diffusion representation (approximate vs exact)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # `data_nu` is the representation before the inverse PCA step –
        # diffusing in this space is fast and memory‑efficient.
        data = graph.data_nu
    else:
        # Exact mode – use the full‑dimensional matrix.
        data = scprep.utils.toarray(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse `t` steps
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Diffusing … (t = %d)" % t)
    data_imputed = _diffuse(data, diff_op, t)

    # ------------------------------------------------------------------
    # 5️⃣  Bring the diffused data back to the original (log‑) space
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Map from the low‑dim representation to the original gene space.
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # Inverse of log1p → expm1
    denoised = np.expm1(data_imputed)

    # Numerical safety: avoid exact zeros (Poisson NLL would blow up)
    eps = np.finfo(denoised.dtype).tiny
    denoised = np.maximum(denoised, eps)

    # ------------------------------------------------------------------
    # 6️⃣  Rescale each cell to its original library size
    # ------------------------------------------------------------------
    denoised = _scale_to_original_library(X, denoised)

    # Final sanity check – non‑negative values only
    denoised = np.maximum(denoised, 0.0)

    if verbose:
        print("[magic_denoise] Finished – shape:", denoised.shape)

    return denoised
