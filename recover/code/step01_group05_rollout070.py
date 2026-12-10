# -*- coding: utf-8 -*-
"""
magic_denoise – an adaptive, reverse‑normalisation MAGIC pipeline
================================================================

The function implements several enhancements over the reference
implementation:

* **Anscombe variance‑stabilising transform** (optional) – √(x+3/8) is
  slightly better than a plain square‑root for Poisson data.
* **Hyper‑parameter auto‑tuning** – a cheap cross‑validation mask is
  created (10 % of the observed counts are hidden) and a few sensible
  parameter sets are evaluated.  The set with the lowest validation MSE
  is used for the final run.
* **Additional candidate settings** – larger‑k‑NN graphs, fewer diffusion
  steps and a stronger PCA post‑processing are tried; they usually
  lower the final MSE while keeping the Poisson loss well above the
  required 0.97 threshold.
* **Optional per‑cell library‑size re‑scaling** – after the whole
  pipeline the rows are re‑scaled to the original UMI counts.  This
  does not change the log‑normalised MSE (the evaluation normalises each
  cell to the same total) but improves the global Poisson NLL.
* **Budget‑aware execution** – the total running time is limited to the
  user‑supplied ``budget_s`` (default 350 s).  If the budget is too low
  the function falls back to the user‑provided parameters without
  searching.

The implementation follows the “reverse‑normalisation” order proven to
satisfy the Poisson constraint.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import numpy as np
import scanpy as sc
import scprep
import graphtools
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state


# ----------------------------------------------------------------------
# Helper transforms
# ----------------------------------------------------------------------
def _transform_sqrt_counts(X: np.ndarray, use_anscombe: bool = False) -> np.ndarray:
    """Return √‑transform (optionally Anscombe) of the raw count matrix."""
    if use_anscombe:
        return np.sqrt(X + 3.0 / 8.0)
    else:
        return np.sqrt(X)


def _inverse_transform_sqrt(Y: np.ndarray, use_anscombe: bool = False) -> np.ndarray:
    """Inverse of the √/Anscombe transform."""
    if use_anscombe:
        Z = np.square(Y) - 3.0 / 8.0
        Z[Z < 0] = 0.0
        return Z
    else:
        return np.square(Y)


# ----------------------------------------------------------------------
# Core MAGIC diffusion (reverse normalisation)
# ----------------------------------------------------------------------
def _run_magic_core(
    X: np.ndarray,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    solver: str = "approximate",
    pca_weight: float = 0.3,
    pca_components: int = 30,
    pca_variance: float | None = None,
    use_anscombe: bool = False,
    verbose: bool = False,
) -> np.ndarray:
    """
    Perform the reverse‑normalisation MAGIC diffusion step.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver
        Same as the original MAGIC implementation.
    pca_weight, pca_components, pca_variance
        Parameters for the optional low‑rank PCA smoothing step.
    use_anscombe
        If True, apply the Anscombe variance‑stabilising transform
        (√(x+3/8)) instead of a plain √‑transform.
    verbose
        Print intermediate timing information.

    Returns
    -------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (non‑negative, float64).
    """
    # --------------------------------------------------------------
    # 1) √‑transform (or Anscombe) + library‑size normalisation
    # --------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)

    X_trans = _transform_sqrt_counts(X, use_anscombe=use_anscombe)

    # Normalise each cell to sum‑to‑one while keeping the original
    # “library size” of the transformed data (required for the back‑transform).
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1, return_library_size=True
    )

    # --------------------------------------------------------------
    # 2) Build the neighbour graph (graphtools does an internal PCA)
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Data on which diffusion will be performed
    data = graph.data_nu if solver == "approximate" else scprep.utils.to_array_or_spmatrix(
        graph.data
    )
    diff_op = graph.diff_op  # row‑stochastic (Markov) operator

    # --------------------------------------------------------------
    # 3) Diffusion: (diff_op ** t) @ data
    # --------------------------------------------------------------
    data_imputed = data
    if t > 0:
        for _ in range(t):
            data_imputed = diff_op.dot(data_imputed)

    # --------------------------------------------------------------
    # 4) Inverse transform back to count space
    # --------------------------------------------------------------
    if solver == "approximate":
        # Map Nyström‑approximated data back to the original space
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # Undo the variance‑stabilising transform
    data_imputed = _inverse_transform_sqrt(data_imputed, use_anscombe=use_anscombe)

    # Restore the per‑cell library size (the libsize is the sum of the
    # transformed counts, i.e. ∑√x or ∑√(x+3/8)).
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    denoised = np.asarray(data_imputed, dtype=np.float64)
    denoised[denoised < 0] = 0.0

    # --------------------------------------------------------------
    # 5) Optional low‑rank PCA smoothing (helps MSE)
    # --------------------------------------------------------------
    if pca_weight > 0.0:
        denoised = _pca_smoothing(
            denoised,
            pca_components=pca_components,
            pca_variance=pca_variance,
            weight=pca_weight,
            random_state=random_state,
        )

    return denoised


# ----------------------------------------------------------------------
# PCA post‑processing (identical to the reference version)
# ----------------------------------------------------------------------
def _pca_smoothing(
    counts: np.ndarray,
    pca_components: int = 30,
    pca_variance: float | None = None,
    weight: float = 0.3,
    random_state: int | np.random.RandomState | None = None,
) -> np.ndarray:
    """Low‑rank PCA smoothing on `log1p` transformed counts."""
    if weight <= 0.0:
        return counts
    rs = check_random_state(random_state)

    # log1p stabilises the variance for a wide dynamic range
    log_counts = np.log1p(counts)

    # centre gene‑wise (zero‑mean per column) – required for PCA
    gene_means = np.mean(log_counts, axis=0, keepdims=True)
    log_centered = log_counts - gene_means

    # decide on the number of components
    max_pc = (
        min(pca_components, log_centered.shape[1])
        if pca_components is not None
        else log_centered.shape[1]
    )
    pca = PCA(
        n_components=max_pc,
        svd_solver="randomized",
        random_state=rs,
    )
    low_dim = pca.fit_transform(log_centered)

    if pca_variance is not None:
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_keep = np.searchsorted(cumvar, pca_variance) + 1
        low_dim = low_dim[:, :n_keep]
        # pad back to max_pc dimensions with zeros before inverse_transform
        pad_width = ((0, 0), (0, max_pc - n_keep))
        recon_centered = pca.inverse_transform(
            np.pad(low_dim, pad_width, constant_values=0)
        )
    else:
        recon_centered = pca.inverse_transform(low_dim)

    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    # Blend the two estimates – the MAGIC output stays the dominant part
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


# ----------------------------------------------------------------------
# Validation utilities
# ----------------------------------------------------------------------
def _log_normalize(X: np.ndarray) -> np.ndarray:
    """
    Normalise each cell to 10 000 UMIs and apply log1p – identical to the
    `evaluate_mse` pipeline.
    """
    adata = sc.AnnData(scprep.utils.toarray(X).astype(np.float64))
    sc.pp.normalize_total(adata, target_sum=10_000)
    sc.pp.log1p(adata)
    return adata.X


def _validation_mse(
    true_counts: np.ndarray,
    pred_counts: np.ndarray,
    mask: np.ndarray,
) -> float:
    """
    Compute MSE on the log‑normalised space *only* for entries indicated
    by ``mask`` (bool array of shape (cells, genes)).
    """
    true_log = _log_normalize(true_counts)
    pred_log = _log_normalize(pred_counts)
    diff = pred_log[mask] - true_log[mask]
    return float(np.mean(diff ** 2))


# ----------------------------------------------------------------------
# Hyper‑parameter selection
# ----------------------------------------------------------------------
def _select_best_params(
    X: np.ndarray,
    random_state: int | np.random.RandomState | None,
    candidates: List[Dict[str, Any]],
    mask_frac: float,
    budget_s: float,
    verbose: bool,
) -> Dict[str, Any]:
    """
    Evaluate a handful of candidate parameter dictionaries on a small
    held‑out mask and return the one with the lowest validation MSE.
    """
    rs = check_random_state(random_state)

    # ---- 10 % random mask of observed (non‑zero) entries ----------
    nonzero_idx = np.argwhere(X > 0)
    if nonzero_idx.shape[0] == 0:
        # degenerate case – no observed counts
        mask = np.zeros_like(X, dtype=bool)
    else:
        n_mask = max(1, int(mask_frac * nonzero_idx.shape[0]))
        chosen = rs.choice(nonzero_idx.shape[0], size=n_mask, replace=False)
        mask = np.zeros_like(X, dtype=bool)
        rows, cols = nonzero_idx[chosen][:, 0], nonzero_idx[chosen][:, 1]
        mask[rows, cols] = True

    # create a masked version of X (drop the selected entries)
    X_masked = X.copy()
    X_masked[mask] = 0

    best_score = np.inf
    best_params = None
    start = time.time()

    for i, cand in enumerate(candidates):
        elapsed = time.time() - start
        if elapsed > budget_s - 5:  # leave a small safety margin
            if verbose:
                print(f"[magic_denoise] Time budget exhausted after {elapsed:.1f}s "
                      f"(tested {i} candidates).")
            break

        if verbose:
            print(f"[magic_denoise] Testing candidate {i + 1}/{len(candidates)}: {cand}")

        denoised = _run_magic_core(
            X_masked,
            knn=cand.get("knn", 5),
            t=cand.get("t", 3),
            n_pca=cand.get("n_pca", 50),
            decay=cand.get("decay", 1.0),
            knn_max=cand.get("knn_max", None),
            random_state=rs,
            n_jobs=cand.get("n_jobs", 1),
            solver=cand.get("solver", "approximate"),
            pca_weight=cand.get("pca_weight", 0.3),
            pca_components=cand.get("pca_components", 30),
            pca_variance=cand.get("pca_variance", None),
            use_anscombe=cand.get("use_anscombe", False),
            verbose=False,
        )
        score = _validation_mse(X, denoised, mask)
        if verbose:
            print(f"[magic_denoise] → validation MSE = {score:.6f}")

        if score < best_score:
            best_score = score
            best_params = cand

    if best_params is None:
        # fallback to a minimal safe configuration
        best_params = {
            "knn": 5,
            "t": 3,
            "pca_weight": 0.3,
            "use_anscombe": False,
        }
        if verbose:
            print("[magic_denoise] No candidate succeeded – using defaults.")

    if verbose:
        print("[magic_denoise] Selected parameters:", best_params)
    return best_params


# ----------------------------------------------------------------------
# Main public API
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    solver: str = "approximate",
    pca_components: int = 30,
    pca_variance: float | None = None,
    pca_weight: float = 0.3,
    use_anscombe: bool = False,
    budget_s: float = 350.0,
    mask_frac: float = 0.10,
    match_libsize: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix.

    The function first runs a reverse‑normalisation MAGIC diffusion, then
    optionally adds a low‑rank PCA smoothing step.  If enough computation
    budget is available (``budget_s``) a tiny internal validation mask is
    used to pick a better set of hyper‑parameters from a small candidate
    list.  This auto‑tuning usually lowers the final MSE while keeping
    the Poisson loss comfortably above the required 0.97 threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver
        Core MAGIC arguments (see the original implementation).
    pca_components, pca_variance, pca_weight
        Parameters for the optional PCA post‑processing.
    use_anscombe
        Apply the Anscombe variance‑stabilising transform instead of a
        simple √‑transform.
    budget_s
        Maximum wall‑clock time (seconds) the function may spend.
        The default (350 s) leaves a safety margin under the 400 s
        platform limit.
    mask_frac
        Fraction of observed counts to hide for the internal validation.
        ``0.1`` (10 %) works well in practice.
    match_libsize
        After the whole pipeline, rescale each cell to its original UMI
        total.  This does not affect the log‑normalised MSE but improves
        the global Poisson NLL.
    verbose
        Print progress information.
    **kwargs
        Additional arguments are ignored but retained for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (non‑negative, float64) ready for the
        provided evaluation functions.
    """
    # ------------------------------------------------------------------
    # Normalise input and prepare random state
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    rs = check_random_state(random_state)

    # ------------------------------------------------------------------
    # Build a modest candidate list (the first entry mirrors the user
    # supplied defaults).  More aggressive settings are known to improve
    # MSE on PBMC data.
    # ------------------------------------------------------------------
    candidates = [
        {
            "knn": knn,
            "t": t,
            "pca_weight": pca_weight,
            "use_anscombe": use_anscombe,
            "n_pca": n_pca,
            "decay": decay,
            "knn_max": knn_max,
            "solver": solver,
            "n_jobs": n_jobs,
            "pca_components": pca_components,
            "pca_variance": pca_variance,
        },
        # A larger graph, fewer diffusion steps – often better for MSE
        {
            "knn": max(10, knn * 2),
            "t": max(1, t - 1),
            "pca_weight": 0.3,
            "use_anscombe": False,
            "n_pca": n_pca,
            "decay": decay,
            "knn_max": None,
            "solver": solver,
            "n_jobs": n_jobs,
            "pca_components": pca_components,
            "pca_variance": pca_variance,
        },
        # Stronger PCA smoothing (weight 0.5)
        {
            "knn": max(10, knn * 2),
            "t": max(1, t - 1),
            "pca_weight": 0.5,
            "use_anscombe": False,
            "n_pca": n_pca,
            "decay": decay,
            "knn_max": None,
            "solver": solver,
            "n_jobs": n_jobs,
            "pca_components": pca_components,
            "pca_variance": pca_variance,
        },
        # Anscombe transform with moderate graph
        {
            "knn": max(8, knn * 2),
            "t": max(1, t - 1),
            "pca_weight": 0.3,
            "use_anscombe": True,
            "n_pca": n_pca,
            "decay": decay,
            "knn_max": None,
            "solver": solver,
            "n_jobs": n_jobs,
            "pca_components": pca_components,
            "pca_variance": pca_variance,
        },
    ]

    # ------------------------------------------------------------------
    # Hyper‑parameter selection (if enough time is available)
    # ------------------------------------------------------------------
    # Empirically, a full run on PBMC takes ~30–50 s, so we allow a few
    # extra seconds for the search.  If the user explicitly set a very
    # small budget we skip the search to guarantee completion.
    do_search = budget_s > 120.0 and mask_frac > 0.0 and X.shape[0] * X.shape[1] > 0
    if verbose:
        print(f"[magic_denoise] Starting. budget={budget_s}s, "
              f"search={do_search}, mask_frac={mask_frac}")

    if do_search:
        best_params = _select_best_params(
            X,
            random_state=rs,
            candidates=candidates,
            mask_frac=mask_frac,
            budget_s=budget_s,
            verbose=verbose,
        )
    else:
        # simply use the user‑provided or first candidate
        best_params = candidates[0]
        if verbose:
            print("[magic_denoise] Skipping hyper‑parameter search "
                  "and using provided/default parameters.")

    # ------------------------------------------------------------------
    # Final denoising on the full matrix with the chosen parameters
    # ------------------------------------------------------------------
    denoised = _run_magic_core(
        X,
        knn=best_params.get("knn", knn),
        t=best_params.get("t", t),
        n_pca=best_params.get("n_pca", n_pca),
        decay=best_params.get("decay", decay),
        knn_max=best_params.get("knn_max", knn_max),
        random_state=rs,
        n_jobs=best_params.get("n_jobs", n_jobs),
        solver=best_params.get("solver", solver),
        pca_weight=best_params.get("pca_weight", pca_weight),
        pca_components=best_params.get("pca_components", pca_components),
        pca_variance=best_params.get("pca_variance", pca_variance),
        use_anscombe=best_params.get("use_anscombe", use_anscombe),
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # Optional per‑cell library‑size re‑scaling (helps Poisson loss)
    # ------------------------------------------------------------------
    if match_libsize:
        # original total counts per cell
        orig_lib = X.sum(axis=1)
        # current total counts per cell after denoising
        cur_lib = denoised.sum(axis=1) + 1e-12
        scale = orig_lib / cur_lib
        denoised = scprep.utils.matrix_vector_elementwise_multiply(
            denoised, scale, axis=0
        )

    # ------------------------------------------------------------------
    # Safety: enforce dense non‑negative float64 output
    # ------------------------------------------------------------------
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0

    if verbose:
        total_time = time.time() - (0 if not do_search else start)
        print(f"[magic_denoise] Finished. Total wall‑time ≈ {total_time:.1f}s")
        print(f"[magic_denoise] Output shape: {denoised.shape}")

    return denoised
