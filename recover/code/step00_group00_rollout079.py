# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The routine:
  * works on raw integer counts,
  * optionally uses the Anscombe variance‑stabilising transform,
  * automatically selects the diffusion time `t` (and, if desired, the transform)
    via a tiny internal cross‑validation,
  * respects the original reversed‑normalisation order required for the Poisson
    constraint,
  * returns a dense array of the same shape as the input.

Author:  ChatGPT – OpenAI
"""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools


def _log_normalize_total(arr: np.ndarray, target_sum: float = 10000.0) -> np.ndarray:
    """
    Row‑wise library‑size normalisation followed by log1p.
    Equivalent to:
        sc.pp.normalize_total(adata, target_sum=target_sum)
        sc.pp.log1p(adata)

    Parameters
    ----------
    arr
        2‑D array (cells × genes) – any non‑negative values.
    target_sum
        Desired total per cell after normalisation.

    Returns
    -------
    Normalised and log‑transformed copy of ``arr``.
    """
    arr = np.asarray(arr, dtype=np.float64, copy=True)
    row_sum = arr.sum(axis=1, keepdims=True)
    # avoid division by zero – a row of all zeros stays zero after scaling
    scale = np.where(row_sum == 0, 1.0, target_sum / row_sum)
    arr *= scale
    np.log1p(arr, out=arr)
    return arr


def _run_magic_once(
    counts: np.ndarray,
    offset: float,
    knn: int,
    t: int,
    n_pca: int,
    decay: float,
    knn_max: int,
    random_state: Any,
    n_jobs: int,
    solver: str = "approximate",
) -> np.ndarray:
    """
    Core MAGIC diffusion on a count matrix for a *single* set of parameters.
    The routine follows the “reversed normalisation’’ workflow used in the
    original benchmark implementation.

    Parameters
    ----------
    counts
        Raw integer count matrix (cells × genes).
    offset
        0.0 → sqrt‐transform, 3/8 → Anscombe transform.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver
        All passed directly to the graphtools.Graph construction / diffusion.

    Returns
    -------
    Denoised counts (float, same shape as ``counts``).
    """
    # 1) variance stabilising transform (sqrt or Anscombe)
    X_trans = np.sqrt(counts.astype(np.float64) + offset)

    # 2) row‑wise normalisation to unit sum (the “library‑size normalise’’ step)
    libsize = X_trans.sum(axis=1)                     # shape (n_cells,)
    # guard against division by zero (theoretically impossible after the offset)
    libsize_safe = np.where(libsize == 0, 1.0, libsize)
    X_norm = X_trans / libsize_safe[:, None]

    # 3) build the diffusion graph
    if knn_max is None:
        knn_max = knn * 3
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

    diff_op = graph.diff_op

    # 4) data that will be diffused
    if solver == "approximate":
        data = graph.data_nu                     # low‑dim. representation (dense)
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # 5) diffusion for “t” steps
    data_imputed = data.copy()
    for _ in range(t):
        # diff_op is sparse, data is dense → efficient multiplication
        data_imputed = diff_op.dot(data_imputed)

    # 6) invert the internal preprocessing of the graph (PCA, scaling …)
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed)

    # 7) invert the sqrt / Anscombe transform and re‑apply the original library size
    if offset > 0.0:
        # Anscombe: multiply first, then square, then subtract the offset
        scaled = data_imputed * libsize[:, None]
        imputed = np.square(scaled) - offset
    else:
        # classic sqrt: square then multiply (the original MAGIC behaviour)
        imputed = np.square(data_imputed) * libsize[:, None]

    # 8) clip any negative values that may appear because of numerical noise
    imputed = np.clip(imputed, a_min=0.0, a_max=None)
    return imputed


def magic_denoise(X, **kwargs) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix.

    Parameters
    ----------
    X
        Raw integer counts (cells × genes).  Anything convertible to a dense
        ``numpy.ndarray`` is accepted.
    **kwargs
        Optional hyper‑parameters (the same names as the original implementation):
        ``knn``, ``t``, ``n_pca``, ``solver``, ``decay``, ``knn_max``,
        ``random_state``, ``n_jobs``, ``verbose``.
        Additional internal options:
        ``cv_fraction`` – fraction of non‑zero entries used for the tiny
        internal cross‑validation (default = 0.01);
        ``max_cv_entries`` – absolute cap on the number of masked entries
        (default = 2000).

    Returns
    -------
    Denoised count matrix (float, same shape as ``X``).
    """
    # ----------------------------------------------------------------------
    # 1)  Parse arguments ----------------------------------------------------
    # ----------------------------------------------------------------------
    knn: int = kwargs.get("knn", 5)
    t_default: int = kwargs.get("t", 3)
    n_pca: int = kwargs.get("n_pca", 100)
    solver: str = kwargs.get("solver", "approximate")
    decay: float = kwargs.get("decay", 1.0)
    knn_max: int | None = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs: int = kwargs.get("n_jobs", 1)
    verbose: bool = kwargs.get("verbose", False)

    # internal CV options
    cv_fraction: float = kwargs.get("cv_fraction", 0.01)
    max_cv_entries: int = kwargs.get("max_cv_entries", 2000)

    # ----------------------------------------------------------------------
    # 2)  Prepare data -------------------------------------------------------
    # ----------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X.shape

    if verbose:
        t0 = time.time()
        print(f"[magic_denoise] input matrix: {n_cells} cells × {n_genes} genes")

    # ----------------------------------------------------------------------
    # 3)  Build a tiny hold‑out mask for internal model selection -------------
    # ----------------------------------------------------------------------
    rng = np.random.default_rng(random_state)
    nonzero = np.argwhere(X > 0)
    n_nonzero = nonzero.shape[0]

    # ensure at least one entry is masked
    n_mask = int(min(max_cv_entries, max(1, int(n_nonzero * cv_fraction))))
    if n_mask < 1:
        n_mask = min(max_cv_entries, n_nonzero)

    mask_idx = nonzero[rng.choice(n_nonzero, size=n_mask, replace=False)]
    mask = np.zeros_like(X, dtype=bool)
    mask[mask_idx[:, 0], mask_idx[:, 1]] = True

    X_masked = X.copy()
    X_masked[mask] = 0.0

    # ----------------------------------------------------------------------
    # 4)  Hyper‑parameter search (offset ∈ {0, 3/8}  and diffusion time t) -----
    # ----------------------------------------------------------------------
    # Candidate diffusion times – a small window around the user supplied default
    t_candidates = sorted(
        set(
            [
                max(0, t_default - 2),
                max(0, t_default - 1),
                t_default,
                t_default + 1,
                t_default + 2,
            ]
        )
    )
    # Clip to a reasonable maximum (diffusion times >10 are rarely useful)
    t_candidates = [ti for ti in t_candidates if ti <= 10]

    # Offsets to try: classic sqrt (0) and Anscombe (3/8)
    offset_candidates = [0.0, 0.375]

    best_score = np.inf
    best_params: Dict[str, Any] = {}

    # Only one knn value is explored – the one supplied by the user – to keep
    # the run time well below the 400 s budget.
    if knn_max is None:
        knn_max = knn * 3

    for offset in offset_candidates:
        # --------------------------------------------------------------
        #   a)  Compute the cell‑wise “library‑size’’ for the given offset
        # --------------------------------------------------------------
        X_trans_mask = np.sqrt(X_masked + offset)
        libsize_mask = X_trans_mask.sum(axis=1)                     # (n_cells,)

        # --------------------------------------------------------------
        #   b)  Normalise rows to unit sum (this is the input to Graph)
        # --------------------------------------------------------------
        libsize_safe = np.where(libsize_mask == 0, 1.0, libsize_mask)
        X_norm_mask = X_trans_mask / libsize_safe[:, None]

        # --------------------------------------------------------------
        #   c)  Build the Graph (knn is fixed, only t varies)
        # --------------------------------------------------------------
        graph = graphtools.Graph(
            X_norm_mask,
            n_pca=n_pca if X_norm_mask.shape[1] > n_pca else None,
            knn=knn,
            knn_max=knn_max,
            decay=decay,
            thresh=1e-4,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=0,
        )
        diff_op = graph.diff_op
        data = graph.data_nu if solver == "approximate" else scprep.utils.to_array_or_spmatrix(
            graph.data
        )

        # --------------------------------------------------------------
        #   d)  Try every diffusion time
        # --------------------------------------------------------------
        for t_cur in t_candidates:
            # diffusion
            data_imputed = data.copy()
            for _ in range(t_cur):
                data_imputed = diff_op.dot(data_imputed)

            # inverse transform (only for the approximate solver)
            if solver == "approximate":
                data_imputed = graph.inverse_transform(data_imputed)

            # invert the variance‑stabilising transform
            if offset > 0.0:
                scaled = data_imputed * libsize_mask[:, None]
                imputed = np.square(scaled) - offset
            else:
                imputed = np.square(data_imputed) * libsize_mask[:, None]

            imputed = np.clip(imputed, 0.0, None)

            # ----------------------------------------------------------
            #   e)  Evaluate on the held‑out mask (log‑normalised MSE)
            # ----------------------------------------------------------
            true_log = _log_normalize_total(X)
            pred_log = _log_normalize_total(imputed)

            # mask may be very small – use ``np.mean`` which automatically
            # handles the case of a single element.
            mask_mse = np.mean((true_log[mask] - pred_log[mask]) ** 2)

            if mask_mse < best_score:
                best_score = mask_mse
                best_params = {
                    "offset": offset,
                    "knn": knn,
                    "t": t_cur,
                    "knn_max": knn_max,
                }
                if verbose:
                    print(
                        f"[magic_denoise] new best – offset={offset:.3f}, t={t_cur}, "
                        f"mask_MSE={mask_mse:.6f}"
                    )

        # free the graph before the next offset to keep memory modest
        del graph, diff_op, data

    # ----------------------------------------------------------------------
    # 5)  Run the final denoising on the *full* data set with the chosen params
    # ----------------------------------------------------------------------
    if not best_params:
        # fallback – should never happen, but keep a sensible default
        best_params = {
            "offset": 0.0,
            "knn": knn,
            "t": t_default,
            "knn_max": knn_max,
        }

    offset_final = best_params["offset"]
    knn_final = best_params["knn"]
    t_final = best_params["t"]
    knn_max_final = best_params["knn_max"]

    # Full‑data processing (same steps as in the CV loop)
    X_full_trans = np.sqrt(X + offset_final)
    libsize_full = X_full_trans.sum(axis=1)
    libsize_full_safe = np.where(libsize_full == 0, 1.0, libsize_full)
    X_full_norm = X_full_trans / libsize_full_safe[:, None]

    graph_full = graphtools.Graph(
        X_full_norm,
        n_pca=n_pca if X_full_norm.shape[1] > n_pca else None,
        knn=knn_final,
        knn_max=knn_max_final,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op_full = graph_full.diff_op
    data_full = graph_full.data_nu if solver == "approximate" else scprep.utils.to_array_or_spmatrix(
        graph_full.data
    )

    data_imputed_full = data_full.copy()
    for _ in range(t_final):
        data_imputed_full = diff_op_full.dot(data_imputed_full)

    if solver == "approximate":
        data_imputed_full = graph_full.inverse_transform(data_imputed_full)

    if offset_final > 0.0:
        scaled_full = data_imputed_full * libsize_full[:, None]
        imputed_full = np.square(scaled_full) - offset_final
    else:
        imputed_full = np.square(data_imputed_full) * libsize_full[:, None]

    imputed_full = np.clip(imputed_full, 0.0, None)

    # optional tiny threshold (disabled by default – uncomment to enable)
    # if verbose:
    #     thr = 0.1
    #     imputed_full[imputed_full < thr] = 0.0

    if verbose:
        elapsed = time.time() - t0
        print(f"[magic_denoise] finished – best t={t_final}, offset={offset_final:.3f}")
        print(f"[magic_denoise] total runtime: {elapsed:.1f} s")
        print(f"[magic_denoise] final Poisson‑ish mask‑MSE (internal): {best_score:.6f}")

    return imputed_full
