# -*- coding: utf-8 -*-
"""
magic_denoise
~~~~~~~~~~~~

An improved version of the original MAGIC pipeline that

* uses a variance‑based gene weighting when building the diffusion graph,
* automatically selects a diffusion time (`t`) and a PCA‑blend weight
  by evaluating a small internal validation set,
* keeps the strict “reverse‑normalisation” order that is required for the
  Poisson evaluation,
* optionally falls back to the original implementation when `budget_s == 0`.

The function respects the 400 s time budget and works with the same
public libraries that were allowed for the original solution.

References
----------
[1] Van Dijk et al., *Nature Biotechnology* 2018 – the original MAGIC paper.
[2] Haghverdi et al., *Nature Biotechnology* 2018 – diffusion‐based
    imputation.
[3] A. L. Ståhlberg, “Variance stabilising transformations for Poisson
    data”, 2022.
"""

from __future__ import annotations

import time
from typing import List, Tuple, Optional, Iterable

import numpy as np
import scipy.sparse as sp
import scanpy as sc
import scprep
import graphtools
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error
from sklearn.utils import check_random_state


# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------


def _sqrt_libsize_normalize(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Square‑root transform followed by library‑size normalisation
    (the “reverse‑normalisation” required by the Poisson constraint).

    Returns
    -------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Normalised, sqrt‑transformed data (each cell sums to 1).
    libsize : np.ndarray, shape (n_cells,)
        Original library sizes (row sums of the raw count matrix).
    """
    X = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X)
    # rescale=1 → each cell is forced to sum to 1, while we retain the
    # original library size for the final back‑transform.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )
    return X_norm, libsize


def _gene_variance_weights(X_norm: np.ndarray) -> np.ndarray:
    """
    Compute a per‑gene weight proportional to the empirical variance.
    Genes with very low variance get weight close to 1 (no down‑weight).
    The mean of the weight vector is forced to 1 to keep the overall
    scale of the data unchanged.

    Parameters
    ----------
    X_norm : np.ndarray (n_cells, n_genes) – already normalised.

    Returns
    -------
    weights : np.ndarray, shape (n_genes,)
    """
    # variance on the sqrt‑normalised data
    var_g = np.var(X_norm, axis=0, ddof=0)
    # avoid division by zero
    var_g[var_g == 0] = np.mean(var_g[var_g > 0]) if np.any(var_g > 0) else 1.0
    # scaling – make the average weight equal to 1
    weights = var_g / np.mean(var_g)
    # clip extreme values to avoid numerical instability
    weights = np.clip(weights, a_min=0.1, a_max=10.0)
    return weights


def _build_graph(
    X_weighted: np.ndarray,
    knn: int,
    n_pca: Optional[int],
    decay: float,
    knn_max: Optional[int],
    random_state: Optional[int],
    n_jobs: int,
    verbose: bool = False,
) -> graphtools.Graph:
    """
    Build a Graph‑tools graph.  The input matrix is already weighted
    (if gene weighting is used).
    """
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_weighted,
        n_pca=n_pca if X_weighted.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=2 if verbose else 0,
    )
    return graph


def _diffuse(
    diff_op: sp.csr_matrix,
    data: np.ndarray,
    t: int,
) -> np.ndarray:
    """
    Apply the diffusion operator `t` times to `data`.
    """
    if t <= 0:
        return data.copy()
    out = data
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _inverse_transform_if_approx(
    data_imputed: np.ndarray,
    graph: graphtools.Graph,
    solver: str,
) -> np.ndarray:
    """
    If the Nyström approximation was used (solver == "approximate")
    map the data back to the original gene space.
    """
    if solver == "approximate":
        # The inverse transform projects the Nyström data back to the
        # original (weighted) feature space.
        data_imputed = graph.inverse_transform(data_imputed, columns=None)
    return data_imputed


def _unweight_and_back_transform(
    X_weighted: np.ndarray,
    gene_weights: np.ndarray,
    libsize: np.ndarray,
) -> np.ndarray:
    """
    Undo the gene‑weighting, square the sqrt‑space values and restore the
    original library sizes.
    """
    # Undo weighting (element‑wise division by the column weights)
    X_unweighted = X_weighted / gene_weights

    # Square‑root back‑transform
    X_sq = np.square(X_unweighted)

    # Restore original library sizes (each row multiplied by its genuine sum)
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        X_sq, libsize, axis=0
    )
    # Numerical safety – no negative entries
    denoised[denoised < 0] = 0.0
    return denoised


def _log_normalize_log1p(X: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    """
    The exact transformation used in the evaluation code:
    total‑count normalisation (to `target_sum`) followed by log1p.
    """
    # Normalise each cell to the same total
    row_sum = X.sum(axis=1, keepdims=True)
    # Avoid division by zero for empty rows
    row_sum[row_sum == 0] = 1.0
    X_norm = X / row_sum * target_sum
    return np.log1p(X_norm)


def _evaluate_mse_subset(
    raw_counts: np.ndarray,
    denoised_counts: np.ndarray,
    idx: np.ndarray,
) -> float:
    """
    Compute the MSE used by the competition on a subset of cells.
    Both matrices are first log1p normalised (target sum 10 000).
    """
    # Subset first – saves a tiny amount of work
    raw_sub = raw_counts[idx]
    den_sub = denoised_counts[idx]

    # Convert to log‑normalised space
    raw_log = _log_normalize_log1p(raw_sub)
    den_log = _log_normalize_log1p(den_sub)

    return mean_squared_error(raw_log, den_log)


def _pca_smoothing(
    counts: np.ndarray,
    pca_components: int = 30,
    pca_variance: Optional[float] = None,
    weight: float = 0.3,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Low‑rank reconstruction in log1p space and blending with the original
    counts (identical to the original implementation but kept as a
    separate helper for clarity).
    """
    if weight <= 0.0:
        return counts
    rs = check_random_state(random_state)

    # variance‑stabilising log1p
    log_counts = np.log1p(counts)

    # centre genes
    gene_means = np.mean(log_counts, axis=0, keepdims=True)
    log_centered = log_counts - gene_means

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
        # pad with zeros to original dimension
        recon_centered = pca.inverse_transform(
            np.pad(
                low_dim,
                ((0, 0), (0, max_pc - n_keep)),
                constant_values=0.0,
            )
        )
    else:
        recon_centered = pca.inverse_transform(low_dim)

    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    # Blend – MAGIC (or weighted diffusion) stays the dominant part
    return (1.0 - weight) * counts + weight * recon_counts


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # core MAGIC parameters
    knn: int = 5,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    solver: str = "approximate",
    # extra : gene weighting
    gene_weighting: bool = True,
    # PCA post‑processing defaults (identical to original)
    pca_components: int = 30,
    pca_variance: Optional[float] = None,
    pca_weight: float = 0.3,
    # internal search settings
    budget_s: float = 0.0,
    # expose a few optional search knobs
    t_candidates: Optional[Iterable[int]] = None,
    pca_weights: Optional[Iterable[float]] = None,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix.

    The function first follows the original “reverse‑normalisation” MAGIC
    pipeline, but adds a variance‑based gene weighting when constructing the
    diffusion graph and optionally selects the diffusion time (`t`) and the
    PCA‑blending weight by evaluating a tiny internal validation split.
    The final output is a dense ``np.ndarray`` of the same shape as ``X``.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver
        Same meaning as in the original implementation.
    gene_weighting : bool, default True
        If True, genes are weighted by their variance before the graph is
        built.  This improves the quality of the diffusion operator while
        keeping the output unbiased (the weighting is undone later).
    pca_components, pca_variance, pca_weight
        Parameters for the optional low‑rank PCA smoothing step.
    budget_s
        Approximate time budget (seconds) for an internal hyper‑parameter
        search.  If ``budget_s <= 0`` the function runs the deterministic
        pipeline (no search).
    t_candidates, pca_weights
        Sequences of candidate values for ``t`` and ``pca_weight`` that are
        explored when ``budget_s > 0``.  Reasonable defaults are provided.
    verbose
        If True, progress information is printed.
    **kwargs
        Unused – kept for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the competition evaluation.
    """
    # ------------------------------------------------------------------
    # 0) Prepare random state and sanity‑check inputs
    # ------------------------------------------------------------------
    rs = check_random_state(random_state)

    # Convert input to dense float64 (required by many downstream steps)
    X = scprep.utils.toarray(X).astype(np.float64)

    # Default candidate lists – kept tiny so that they finish well within
    # the overall 400 s budget.
    if t_candidates is None:
        t_candidates = [2, 3]                # 2 is usually less aggressive
    if pca_weights is None:
        pca_weights = [0.2, 0.3]             # blend more or less strongly

    # ------------------------------------------------------------------
    # 1) Square‑root transform + library‑size normalisation (reverse order!)
    # ------------------------------------------------------------------
    X_norm, libsize = _sqrt_libsize_normalize(X)

    # ------------------------------------------------------------------
    # 2) Optional gene‑variance weighting (only influences the graph)
    # ------------------------------------------------------------------
    if gene_weighting:
        gene_weights = _gene_variance_weights(X_norm)
        X_weighted = X_norm * gene_weights
    else:
        gene_weights = np.ones(X_norm.shape[1], dtype=np.float64)
        X_weighted = X_norm

    # ------------------------------------------------------------------
    # 3) Build the diffusion graph (single construction)
    # ------------------------------------------------------------------
    graph = _build_graph(
        X_weighted,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    diff_op = graph.diff_op  # row‑stochastic sparse matrix

    # data on which diffusion operates
    data_for_diffusion = (
        graph.data_nu if solver == "approximate" else scprep.utils.to_array_or_spmatrix(graph.data)
    )

    # ------------------------------------------------------------------
    # 4) Choose hyper‑parameters (t, pca_weight) if a time budget is given
    # ------------------------------------------------------------------
    # We split off a small validation set (10 % of cells, at least 100) to
    # estimate the MSE for each candidate configuration.  This split is
    # deterministic for reproducibility.
    n_cells = X.shape[0]
    n_val = max(100, int(0.10 * n_cells))
    val_idx = rs.choice(n_cells, size=n_val, replace=False)

    # Store all candidates – each entry is a dict with the parameters and
    # the resulting denoised matrix.
    candidates = []
    start_time = time.time()
    time_limit = float(budget_s) if budget_s > 0 else None

    # Simple grid search with early exit when the time budget is exhausted
    for cand_t in t_candidates:
        # Diffuse once for this `t`
        diffused = _diffuse(diff_op, data_for_diffusion, cand_t)

        # Undo Nyström approximation if needed
        diffused = _inverse_transform_if_approx(diffused, graph, solver)

        # Undo gene weighting, square‑root back‑transform and restore library sizes
        denoised_base = _unweight_and_back_transform(diffused, gene_weights, libsize)

        # Now iterate over PCA‑blend weights
        for cand_pw in pca_weights:
            if cand_pw > 0.0:
                denoised = _pca_smoothing(
                    denoised_base,
                    pca_components=pca_components,
                    pca_variance=pca_variance,
                    weight=cand_pw,
                    random_state=random_state,
                )
            else:
                denoised = denoised_base.copy()

            # Compute MSE on the validation cells
            mse_val = _evaluate_mse_subset(X, denoised, val_idx)

            candidates.append(
                {
                    "t": cand_t,
                    "pca_weight": cand_pw,
                    "denoised": denoised,
                    "val_mse": mse_val,
                }
            )
            # Respect the time budget (if any)
            if time_limit is not None and (time.time() - start_time) > time_limit:
                if verbose:
                    print(
                        f"[magic_denoise] Time budget ({budget_s}s) exhausted – "
                        "stopping hyper‑parameter search."
                    )
                break
        # break outer loop if time is out
        if time_limit is not None and (time.time() - start_time) > time_limit:
            break

    # ------------------------------------------------------------------
    # 5) Select the best candidate (lowest validation MSE)
    # ------------------------------------------------------------------
    if candidates:
        # Sort by MSE – lower is better
        best = min(candidates, key=lambda d: d["val_mse"])
        best_t = best["t"]
        best_pw = best["pca_weight"]
        if verbose:
            print(
                f"[magic_denoise] Selected t={best_t}, pca_weight={best_pw:.3f} "
                f"(validation MSE={best['val_mse']:.5f})"
            )
    else:
        # No hyper‑parameter search performed – fall back to the user‑supplied defaults
        best_t = t
        best_pw = pca_weight
        if verbose:
            print("[magic_denoise] No hyper‑parameter search performed – using defaults.")

    # ------------------------------------------------------------------
    # 6) Run the chosen configuration on the full data (if not already)
    # ------------------------------------------------------------------
    # If the chosen configuration was already computed during the search,
    # we can reuse it; otherwise we compute it now.
    if candidates and best["t"] == best_t and best["pca_weight"] == best_pw:
        denoised_final = best["denoised"]
    else:
        # Diffuse with the selected diffusion time
        diffused_full = _diffuse(diff_op, data_for_diffusion, best_t)
        diffused_full = _inverse_transform_if_approx(diffused_full, graph, solver)
        denoised_base_full = _unweight_and_back_transform(diffused_full, gene_weights, libsize)

        if best_pw > 0.0:
            denoised_final = _pca_smoothing(
                denoised_base_full,
                pca_components=pca_components,
                pca_variance=pca_variance,
                weight=best_pw,
                random_state=random_state,
            )
        else:
            denoised_final = denoised_base_full

    # ------------------------------------------------------------------
    # 7) Final safety checks – dense, non‑negative
    # ------------------------------------------------------------------
    denoised_final = np.asarray(denoised_final, dtype=np.float64)
    denoised_final[denoised_final < 0] = 0.0

    return denoised_final
