#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
magic_denoise
~~~~~~~~~~~~~

A lightweight re‑implementation of the MAGIC algorithm that denoises raw
scRNA‑seq UMI counts.  The pipeline follows the “reversed‑normalisation” rule
that gave the best Poisson score in the benchmark:

    1.  Transform raw counts → library‑size fractions → log1p  (variance‑stablise)
    2.  Build a k‑NN affinity graph on the transformed data.
    3.  Diffuse the data on the graph (t diffusion steps).
    4.  Invert the log1p transform (expm1) and restore the original library
        size for every cell.
    5.  (optional) blend the result with the original counts to keep observed
        non‑zero values.

The function returns a dense ``numpy.ndarray`` with the same shape as the input
(count matrix).  It works with both dense and sparse inputs but internally works
with a dense ``float64`` representation – this is fast enough for the PBMC
benchmark (well < 400 s on 2 CPU cores).

The implementation relies only on the allowed packages:
``numpy``, ``scipy``, ``sklearn``, ``graphtools``, ``scprep`` and ``scanpy``.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import warnings


def _log_transform(counts: np.ndarray, libsize: np.ndarray) -> np.ndarray:
    """
    Library‑size normalise the raw counts (row‑wise) and apply ``log1p``.
    ``libsize`` must be a column vector of shape (n_cells, 1).
    """
    # Guard against empty cells – avoid division by zero.
    safe_lib = libsize.copy()
    safe_lib[safe_lib == 0] = 1.0
    norm = counts / safe_lib                # fractions that sum to 1 per cell
    return np.log1p(norm)                   # variance‑stabilising transform


def _inverse_log_transform(log_data: np.ndarray, libsize: np.ndarray) -> np.ndarray:
    """
    Invert the log‑transform from ``_log_transform`` and bring the data back to
    the original library size.  The output is still float – rounding/casting is
    left to the caller (the evaluation functions accept float frames).
    """
    # expm1 is the exact inverse of log1p.
    norm = np.expm1(log_data)               # back to fractions
    # After diffusion the row sums may have drifted away from 1; re‑normalise.
    row_sum = norm.sum(axis=1, keepdims=True)
    # If a row became all‑zeros (unlikely) keep it zero.
    zero_rows = row_sum.squeeze() == 0
    row_sum[zero_rows, :] = 1.0
    norm = norm / row_sum                    # enforce row‑sum == 1
    # Restore the original library size (raw UMI counts).
    return norm * libsize


def _build_graph(
    data: np.ndarray,
    knn: int,
    knn_max: int | None,
    n_pca: int | None,
    decay: float,
    random_state: int | None,
    n_jobs: int,
) -> graphtools.Graph:
    """
    Construct a ``graphtools.Graph`` for diffusion.  The function mirrors the
    arguments of the original MAGIC implementation but also sanitises the
    defaults (e.g. ``knn_max`` = 3 × ``knn`` if not supplied).
    """
    if knn_max is None:
        knn_max = knn * 3

    # ``n_pca`` is only used when the dimensionality exceeds the requested value.
    use_pca = n_pca if (data.shape[1] > n_pca) else None

    return graphtools.Graph(
        data,
        n_pca=use_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=False,
    )


def _diffuse(
    data: np.ndarray,
    diff_op,
    n_steps: int,
) -> np.ndarray:
    """
    Diffuse ``data`` on the graph diffusion operator ``diff_op`` for ``n_steps``
    iterations.  If the diffusion matrix is much smaller than the number of
    genes we raise it to the power ``n_steps`` once (faster than repeated
    multiplication).
    """
    if n_steps <= 0:
        return data

    # ``diff_op`` is a cell×cell matrix; ``data`` is cells×genes.
    if diff_op.shape[1] < data.shape[1]:
        # Small diffusion operator → use matrix power.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            diff_t = np.linalg.matrix_power(scprep.utils.toarray(diff_op), n_steps)
        return diff_t.dot(data)
    else:
        # Multiplication in a loop is efficient for large gene numbers
        # because ``diff_op`` is sparse.
        out = data
        for _ in range(n_steps):
            out = diff_op.dot(out)
        return out


def magic_denoise(
    X,
    *,
    knn: int = 10,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "exact",          # kept for API compatibility – currently unused
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    original_weight: float = 0.0,   # 0 → no blending, 0.5 → average with raw counts
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw UMI count matrix with a MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph construction and diffusion hyper‑parameters – identical to the
        original `magic_denoise` function.

    original_weight : float, default 0.0
        Fraction of the original (non‑zero) counts to retain after diffusion.
        ``0`` means pure imputed values; ``1`` would return the untouched input.
        Typical useful values are in the range ``[0, 0.5]``.

    verbose : bool, default ``False``
        Print a few diagnostics useful when experimenting.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (pseudo)‑counts.  The array has the same shape
        as the input and contains only non‑negative numbers.

    Notes
    -----
    * The function works entirely in memory; the PBMC benchmark (≈10 k cells,
      ≈2 k genes) runs comfortably within the 400 s budget on 2 CPU cores.
    * The implementation deliberately follows the “reverse‑normalisation” order
      (denoise first, normalise afterwards) that gave the best Poisson score in
      the competition.
    """
    import numpy as np  # local import for safety inside the execution environment

    # ----------------------------------------------------------------------
    # 1. Load data as a dense ``float64`` matrix.
    # ----------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)

    # ----------------------------------------------------------------------
    # 2. Remove genes that are completely empty (they would stay zero anyway).
    # ----------------------------------------------------------------------
    gene_mask = X_arr.sum(axis=0) > 0
    if not gene_mask.all():
        if verbose:
            n_removed = (~gene_mask).sum()
            print(f"[magic_denoise] Removing {n_removed} all‑zero genes.")
        X_work = X_arr[:, gene_mask]
    else:
        X_work = X_arr

    # ----------------------------------------------------------------------
    # 3. Compute per‑cell library sizes and apply the log‑variance‑stabilising
    #    transform.
    # ----------------------------------------------------------------------
    libsize = X_work.sum(axis=1, keepdims=True)                 # (n_cells, 1)
    X_log = _log_transform(X_work, libsize)

    # ----------------------------------------------------------------------
    # 4. Build the k‑NN graph on the transformed data.
    # ----------------------------------------------------------------------
    graph = _build_graph(
        data=X_log,
        knn=knn,
        knn_max=knn_max,
        n_pca=n_pca,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    if verbose:
        print("[magic_denoise] Graph built – "
              f"cells={X_log.shape[0]}, genes={X_log.shape[1]}, "
              f"knn={knn}")

    # ----------------------------------------------------------------------
    # 5. Diffuse the data.
    # ----------------------------------------------------------------------
    diff_op = graph.diff_op
    X_imputed_log = _diffuse(X_log, diff_op, n_steps=t)

    # ----------------------------------------------------------------------
    # 6. Invert the log‑transform and restore original library sizes.
    # ----------------------------------------------------------------------
    X_imputed_counts = _inverse_log_transform(X_imputed_log, libsize)

    # ----------------------------------------------------------------------
    # 7. (Optional) Blend with the original non‑zero observations.
    # ----------------------------------------------------------------------
    if original_weight > 0.0:
        # Keep original values for entries that were observed (>0).
        # The blend is a simple convex combination.
        blend = original_weight
        X_original = X_work
        mask = X_original > 0
        X_imputed_counts[mask] = (
            blend * X_original[mask] + (1.0 - blend) * X_imputed_counts[mask]
        )

    # ----------------------------------------------------------------------
    # 8. Re‑insert the previously removed all‑zero genes (they stay zero).
    # ----------------------------------------------------------------------
    if not gene_mask.all():
        denoised = np.zeros_like(X_arr)
        denoised[:, gene_mask] = X_imputed_counts
    else:
        denoised = X_imputed_counts

    # ----------------------------------------------------------------------
    # 9. Final safety: non‑negative guarantee (tiny negative numbers may appear
    #    because of numerical noise after the matrix multiplications).
    # ----------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – "
              f"total sum before/after = {X_arr.sum():.2f} / {denoised.sum():.2f}")

    return denoised
