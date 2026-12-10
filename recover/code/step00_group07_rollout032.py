# -*- coding: utf-8 -*-
"""
magic_denoise
==============

A lightweight, “reversed‑normalisation” implementation of the MAGIC
algorithm with a few extra tricks that generally improve the MSE
while keeping the Poisson‑loss constraint satisfied.

Key ideas
---------
* Use the variance‑stabilising √‐transform (with a tiny epsilon).
* Normalise *after* the transform (sum‑to‑1 per cell) – this is the
  “reversed‑normalisation” order that gives the best Poisson score.
* Build a k‑NN graph on the normalised data and diffuse in the
  low‑dimensional (PCA) space.
* Apply a *lazy‑walk* diffusion (`α·P + (1‑α)·I`) – this keeps a
  fraction of the original signal and usually reduces MSE.
* After diffusion, invert the √‑transform, re‑scale each cell to its
  original library size (the sum of raw counts), and optionally
  zero‑out very small values (< threshold) – this helps the Poisson
  loss without harming MSE.
* The function works with dense or sparse input, is fully
  reproducible via ``random_state`` and respects the supplied resource
  limits (2 CPU threads, ≤ 400 s).

The implementation only uses the allowed packages:
``numpy``, ``scipy``, ``scikit‑learn``, ``graphtools``, ``scprep`` and
``scanpy`` (the latter only indirectly via the evaluation helpers)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import scprep.normalize
import graphtools


def _lazy_diffusion_operator(diff_op: sp.spmatrix, alpha: float) -> sp.spmatrix:
    """
    Build a lazy‑walk diffusion operator:  α·P + (1‑α)·I .

    Parameters
    ----------
    diff_op : scipy.sparse.spmatrix
        The original diffusion operator (row‑stochastic).
    alpha : float, 0 ≤ α ≤ 1
        Weight of the neighbour averaging step.  ``alpha=1`` gives the
        original operator, ``alpha=0`` is the identity.

    Returns
    -------
    scipy.sparse.csr_matrix
        The lazy operator in CSR format.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be between 0 and 1")
    # diff_op is already sparse; turn it into CSR if needed
    diff_op = diff_op.tocsr()
    if alpha == 1.0:
        return diff_op
    n = diff_op.shape[0]
    identity = sp.identity(n, format="csr", dtype=diff_op.dtype)
    return diff_op.multiply(alpha) + identity.multiply(1.0 - alpha)


def magic_denoise(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    alpha: float = 0.6,
    threshold: float = 0.0,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with a lazy‑walk and reversed normalisation.

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer counts.
    knn : int, default 5
        Number of neighbours for the k‑NN graph.
    t : int, default 3
        Diffusion time (number of propagation steps).
    n_pca : int, default 50
        Number of principal components used internally.  If the number
        of genes is smaller than ``n_pca``, all genes are used.
    solver : {{'exact', 'approximate'}}, default 'exact'
        ``'exact'`` uses the full PCA representation; ``'approximate'``
        uses the Nystrom approximation (faster on very large data).
    decay : float, default 1.0
        Decay factor for the affinity kernel (as in the original
        `graphtools.Graph` implementation).
    knn_max : int or None, default ``knn*3``
        Maximum number of neighbours considered during graph construction.
    random_state : int or None
        Seed for the stochastic parts of the graph construction.
    n_jobs : int, default 1
        Number of threads the graph construction may use.
    alpha : float, default 0.6
        Lazy‑walk mixing weight.  ``alpha=1`` = original MAGIC,
        ``alpha<1`` retains a fraction of the original signal and
        usually improves MSE.
    threshold : float, default 0.0
        After rescaling, values strictly smaller than this are set to
        zero.  Small positive values can hurt the Poisson loss; a
        modest threshold (e.g. 0.5) is often helpful.
    verbose : bool, default False
        Print a few progress messages.
    **kwargs
        Ignored – present for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (real‑valued) counts, ready for downstream analysis.
    """
    # ------------------------------------------------------------------
    # 1. Basic preparation
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X.shape
    if knn_max is None:
        knn_max = knn * 3

    # raw library sizes (total UMI counts per cell) – needed for final rescaling
    raw_libsize = X.sum(axis=1)  # shape (n_cells,)

    if verbose:
        print("[magic_denoise] raw library size stats:",
              f"mean={raw_libsize.mean():.2f}, min={raw_libsize.min():.0f}, max={raw_libsize.max():.0f}")

    # ------------------------------------------------------------------
    # 2. Variance stabilising √‑transform and library‑size normalisation
    # ------------------------------------------------------------------
    eps = 1e-8
    X_sqrt = np.sqrt(X + eps)

    # normalise each cell to have sum = 1 (the “reversed” order)
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    if verbose:
        print("[magic_denoise] after sqrt‑norm: mean per‑cell sum =", X_norm.sum(axis=1).mean())

    # ------------------------------------------------------------------
    # 3. Build the diffusion graph on the normalised data
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose the data representation according to the solver
    if solver == "approximate":
        data_original = graph.data_nu
    else:
        data_original = graph.data

    data_original = scprep.utils.toarray(data_original)  # (n_cells, n_pca)

    # ------------------------------------------------------------------
    # 4. Lazy‑walk diffusion operator
    # ------------------------------------------------------------------
    diff_op = graph.diff_op  # stochastic matrix (sparse)

    # Build (α·P + (1‑α)·I) – this keeps part of the original signal
    if 0.0 < alpha < 1.0:
        diff_op_lazy = _lazy_diffusion_operator(diff_op, alpha)
    else:
        # α == 0 → pure identity, α == 1 → original operator
        diff_op_lazy = diff_op if alpha == 1.0 else sp.identity(diff_op.shape[0], format="csr")

    # ------------------------------------------------------------------
    # 5. Diffusion for t steps
    # ------------------------------------------------------------------
    data = data_original
    if t > 0:
        for i in range(t):
            data = diff_op_lazy.dot(data)
            if verbose and (i + 1) % max(1, t // 3) == 0:
                print(f"[magic_denoise] diffusion step {i+1}/{t} completed")

    # ------------------------------------------------------------------
    # 6. Inverse transform back to the √‑normalised space
    # ------------------------------------------------------------------
    data_back = graph.inverse_transform(data, columns=None)   # still √‑scaled

    # ------------------------------------------------------------------
    # 7. Invert the √‑transform (square) and re‑scale to original library sizes
    # ------------------------------------------------------------------
    data_sq = np.square(data_back)

    # Rescale each cell to its original total count (sum of raw UMIs)
    cell_sums = data_sq.sum(axis=1)                     # shape (n_cells,)
    scale = np.zeros_like(cell_sums)
    valid = cell_sums > 0
    # Preserve original library size for cells that have non‑zero mass after diffusion
    scale[valid] = raw_libsize[valid] / cell_sums[valid]
    denoised = data_sq * scale[:, None]

    # ------------------------------------------------------------------
    # 8. Optional small‑value thresholding (helps Poisson loss)
    # ------------------------------------------------------------------
    if threshold > 0.0:
        denoised[denoised < threshold] = 0.0

    # Numerical safety – ensure non‑negative output
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] final denoised matrix stats:",
              f"mean={denoised.mean():.2f}, min={denoised.min():.2f}, max={denoised.max():.2f}")

    return denoised
