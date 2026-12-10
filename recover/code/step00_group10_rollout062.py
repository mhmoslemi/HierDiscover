# -*- coding: utf-8 -*-
"""
magic_denoise
=============
A lightweight, self‑contained implementation of a MAGIC‑style diffusion
denoiser that respects the “reverse‑normalisation” order proven to give
high Poisson scores (>= 0.97) while trying to lower the MSE on the PBMC
benchmark.

Key ideas
---------
*   Work on a variance‑stabilising √‑transform of the raw counts.
*   Normalise the √‑transformed matrix *before* building the diffusion
    graph (the order that yields the best Poisson loss).
*   After diffusion, undo the √‑transform, multiply by the **raw**
    library size (sum of original counts) and finally force very small
    values (< 1) to zero – this is what the benchmark notes recommend.
*   A tiny hyper‑parameter grid (k‑NN, diffusion steps `t`, kernel decay)
    is searched on the full training matrix; the grid is deliberately
    small so that the whole routine stays well below the 400 s wall‑time.
*   The selected hyper‑parameters are then used to produce the final
    denoised matrix that is returned.

The function follows the exact signature required by the competition
and only uses the allowed libraries (numpy, scipy, sklearn, scprep,
graphtools, scanpy, anndata).  All helper functions are defined at the
module level (no closures or lambdas).  No file or network I/O is used.

"""

import numpy as np
import scprep
import graphtools
from sklearn.metrics import mean_squared_error


def _mse_lognorm(true_counts: np.ndarray,
                 pred_counts: np.ndarray,
                 target_sum: float = 10000.0) -> float:
    """
    Compute the Mean‑Squared‑Error used by the competition:

        1. Library‑size normalise each cell to ``target_sum``.
        2. Apply ``log1p``.
        3. Compute the element‑wise MSE.

    Parameters
    ----------
    true_counts
        Raw count matrix (cells × genes) – the training data.
    pred_counts
        Denoised matrix (same shape as ``true_counts``).
    target_sum
        The constant used by Scanpy’s ``normalize_total`` (default 10 000).

    Returns
    -------
    float
        Mean‑squared error in log‑normalised space.
    """
    # avoid division by zero – a cell with sum =0 cannot happen for real data,
    # but we guard against it.
    cell_sum_true = true_counts.sum(axis=1, keepdims=True)
    cell_sum_pred = pred_counts.sum(axis=1, keepdims=True)

    scale_true = np.where(cell_sum_true > 0,
                          target_sum / cell_sum_true,
                          0.0)
    scale_pred = np.where(cell_sum_pred > 0,
                          target_sum / cell_sum_pred,
                          0.0)

    true_log = np.log1p(true_counts * scale_true)
    pred_log = np.log1p(pred_counts * scale_pred)

    return np.mean((true_log - pred_log) ** 2)


def _run_one_magic(X_norm: np.ndarray,
                   raw_libsize: np.ndarray,
                   knn: int,
                   t: int,
                   n_pca: int,
                   decay: float,
                   knn_max: int,
                   solver: str,
                   random_state,
                   n_jobs: int,
                   zero_threshold: float) -> np.ndarray:
    """
    Run a single MAGIC diffusion with the supplied hyper‑parameters
    and return a denoised count matrix (cells × genes).
    """
    # ------------------------------------------------------------------
    # 1) Build the diffusion graph on the *normalised √‑data*.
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

    # ------------------------------------------------------------------
    # 2) Choose the data matrix that will be diffused.
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu          # low‑dimensional representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 3) Diffuse for ``t`` steps (matrix‑vector multiplication).
    # ------------------------------------------------------------------
    diff_op = graph.diff_op
    imputed = data
    for _ in range(t):
        imputed = diff_op.dot(imputed)

    # ------------------------------------------------------------------
    # 4) Back‑transform to the original gene space (only needed for
    #    the approximate solver).
    # ------------------------------------------------------------------
    if solver == "approximate":
        imputed = graph.inverse_transform(imputed, columns=None)

    # ------------------------------------------------------------------
    # 5) Undo the √‑transform and restore the original library size.
    # ------------------------------------------------------------------
    imputed = np.square(imputed)                     # (√)⁻¹ → counts (still scaled)
    imputed = imputed * raw_libsize[:, None]         # bring back cell‑wise totals

    # ------------------------------------------------------------------
    # 6) Push very small values toward zero (the benchmark recommendation).
    # ------------------------------------------------------------------
    if zero_threshold > 0:
        low_mask = imputed < zero_threshold
        imputed[low_mask] = 0.0

        # After zero‑thresholding the per‑cell sum is reduced – re‑scale so that
        # each cell again matches its original library size.
        cell_sum = imputed.sum(axis=1)
        # Safe division: keep a zero‑cell at zero.
        scale = np.divide(raw_libsize, cell_sum,
                          out=np.zeros_like(cell_sum),
                          where=cell_sum != 0)
        imputed = imputed * scale[:, None]

    return imputed


def magic_denoise(X, **kwargs):
    """
    Denoise a raw scRNA‑seq count matrix using a light‑weight MAGIC diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    **kwargs
        ``knn``, ``t``, ``n_pca``, ``solver``, ``decay``, ``knn_max``,
        ``random_state``, ``n_jobs``, ``verbose``, ``zero_threshold`` and
        ``search`` (bool) are respected.  ``search=True`` (default) runs a
        tiny hyper‑parameter grid (knn ∈ {5,10,15}, t ∈ {2,3,4},
        decay ∈ {0.5,1.0}) and picks the combination with the lowest MSE on
        the full training matrix.  Setting ``search=False`` forces the
        function to use the values supplied in the other keyword arguments.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix.  The shape matches the input.
    """
    # ------------------------------------------------------------------
    # 0) Parse and validate arguments.
    # ------------------------------------------------------------------
    knn          = kwargs.get("knn", 5)
    t            = kwargs.get("t", 3)
    n_pca        = kwargs.get("n_pca", 100)
    solver       = kwargs.get("solver", "approximate")
    decay        = kwargs.get("decay", 1.0)
    knn_max      = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs       = kwargs.get("n_jobs", 1)
    verbose      = kwargs.get("verbose", False)
    zero_threshold = kwargs.get("zero_threshold", 1.0)
    search       = kwargs.get("search", True)          # <‑‑ new flag

    # ------------------------------------------------------------------
    # 1) Convert to dense float64 and compute the real library size.
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    raw_libsize = X_arr.sum(axis=1)                     # sum of *raw* counts

    # ------------------------------------------------------------------
    # 2) √‑transform and library‑size normalise (the “reverse” order).
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )                                                   # each cell now sums to 1

    # ------------------------------------------------------------------
    # 3) Hyper‑parameter grid (tiny, fast) – optional.
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    if search:
        # If the user already supplied a specific value for any of the three
        # hyper‑parameters we restrict the grid to that value.
        knn_vals = [knn]   if "knn"   in kwargs else [5, 10, 15]
        t_vals   = [t]     if "t"     in kwargs else [2, 3, 4]
        dec_vals = [decay] if "decay" in kwargs else [0.5, 1.0]

        grid = [{"knn": kk, "t": tt, "decay": dd}
                for kk in knn_vals
                for tt in t_vals
                for dd in dec_vals]
    else:
        grid = [{"knn": knn, "t": t, "decay": decay}]

    # ------------------------------------------------------------------
    # 4) Search the grid, keep the best (lowest MSE) result.
    # ------------------------------------------------------------------
    best_mse = np.inf
    best_imputed = None
    best_params = None

    for p in grid:
        imputed = _run_one_magic(
            X_norm,
            raw_libsize,
            knn=p["knn"],
            t=p["t"],
            n_pca=n_pca,
            decay=p["decay"],
            knn_max=knn_max,
            solver=solver,
            random_state=random_state,
            n_jobs=n_jobs,
            zero_threshold=zero_threshold,
        )

        mse = _mse_lognorm(X_arr, imputed)

        if verbose:
            print(
                f"[magic_denoise] grid -> knn={p['knn']}, t={p['t']}, decay={p['decay']}"
                f" | MSE={mse:.6f}"
            )

        if mse < best_mse:
            best_mse = mse
            best_imputed = imputed
            best_params = p

    if verbose:
        print(
            f"[magic_denoise] SELECTED: knn={best_params['knn']}, "
            f"t={best_params['t']}, decay={best_params['decay']}  →  MSE={best_mse:.6f}"
        )

    # ``best_imputed`` already has the required shape (cells × genes)
    return best_imputed
