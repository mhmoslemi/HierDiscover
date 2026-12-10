# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The function `magic_denoise` returns a denoised version of a raw count matrix.
It uses reverse‑normalisation (sqrt‑VST → library‑size normalisation) and a
graph‑diffusion step (graphtools).  Small hyper‑parameter optimisation on a
masked hold‑out and a gene‑wise bias correction improve the log‑normalised
MSE while keeping the Poisson loss below the required threshold.
"""

from __future__ import annotations

import numpy as np
import anndata
import scanpy as sc
import graphtools
import scprep
from scprep.normalize import library_size_normalize
from sklearn.metrics import mean_squared_error
from typing import Tuple, List, Optional, Dict, Any


def _sqrt_vst_normalize(X: np.ndarray, eps: float = 1e-8) -> Tuple[np.ndarray, np.ndarray]:
    """Variance‑stabilising sqrt transform + library‑size normalisation.

    Returns
    -------
    X_norm : array, shape (cells, genes)
        Rows sum to 1 (reverse‑normalisation).
    libsize_sqrt : array, shape (cells,)
        Original row sums of the sqrt‑transformed data (needed for the inverse step).
    """
    X_sqrt = np.sqrt(X + eps)
    X_norm, libsize_sqrt = library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    return X_norm, libsize_sqrt


def _build_diffusion_operator(
    X_norm: np.ndarray,
    knn: int,
    n_pca: int,
    decay: float,
    random_state: Optional[int],
    n_jobs: int,
    knn_max: Optional[int],
    solver: str,
) -> Tuple[graphtools.Graph, Any]:
    """Construct the Graph and return the diffusion operator (sparse matrix)."""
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
    diff_op = graph.diff_op
    return graph, diff_op


def _diffuse_data(
    data: np.ndarray,
    diff_op: Any,
    t: int,
) -> np.ndarray:
    """Apply diffusion operator `t` times."""
    if t <= 0:
        return data
    for _ in range(t):
        data = diff_op.dot(data)
    return data


def _inverse_sqrt_transform(
    data: np.ndarray, libsize_sqrt: np.ndarray
) -> np.ndarray:
    """Undo sqrt‑VST and re‑apply the original (sqrt) library size."""
    # Undo variance‑stabilisation
    data = np.square(data)

    # Multiply each cell by its original sqrt‑library size
    denoised = data * libsize_sqrt[:, None]
    return denoised


def _gene_bias_correction(
    denoised: np.ndarray,
    X_raw: np.ndarray,
    clip_min: float = 0.5,
    clip_max: float = 2.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """Scale each gene so that its column‑sum matches the original column‑sum.

    The scaling factors are clipped to avoid extreme distortions that could
    hurt the Poisson metric.
    """
    raw_gene_sum = X_raw.sum(axis=0)
    den_gene_sum = denoised.sum(axis=0)
    scale = raw_gene_sum / (den_gene_sum + eps)
    scale = np.clip(scale, clip_min, clip_max)
    denoised = denoised * scale
    return denoised


def _core_magic_denoise(
    X_arr: np.ndarray,
    *,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    beta: float = 0.9,
    min_val: float = 0.0,
    verbose: bool = False,
) -> np.ndarray:
    """
    Core MAGIC diffusion pipeline (no hyper‑parameter search).

    Returns a denoised matrix with the same shape as ``X_arr``.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Sqrt‑VST + reverse library normalisation
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = _sqrt_vst_normalize(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Build diffusion graph
    # ------------------------------------------------------------------
    graph, diff_op = _build_diffusion_operator(
        X_norm,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        knn_max=knn_max,
        solver=solver,
    )

    # ------------------------------------------------------------------
    # 3️⃣  Choose data representation (Nyström or exact)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    data_original = data.copy()  # for mixing later

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse
    # ------------------------------------------------------------------
    data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 5️⃣  Mix with original normalised signal (beta)
    # ------------------------------------------------------------------
    if beta < 1.0:
        data = beta * data + (1.0 - beta) * data_original

    # ------------------------------------------------------------------
    # 6️⃣  Inverse Nyström if needed
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    # ------------------------------------------------------------------
    # 7️⃣  Undo sqrt‑VST and restore library size
    # ------------------------------------------------------------------
    denoised = _inverse_sqrt_transform(data, libsize_sqrt)

    # ------------------------------------------------------------------
    # 8️⃣  Gene‑wise bias correction (helps MSE)
    # ------------------------------------------------------------------
    denoised = _gene_bias_correction(denoised, X_arr)

    # ------------------------------------------------------------------
    # 9️⃣  Numerical safety
    # ------------------------------------------------------------------
    np.maximum(denoised, min_val, out=denoised)

    if verbose:
        print("[magic_denoise]  shape:", X_arr.shape)
        print("[magic_denoise]  total counts after denoise :", denoised.sum())
        print("[magic_denoise]  non‑zero fraction :", np.count_nonzero(denoised) / denoised.size)

    return denoised


def _masked_mse(
    X_raw: np.ndarray,
    denoised: np.ndarray,
    mask: np.ndarray,
) -> float:
    """
    Compute MSE on the *mask* after the exact same normalisation used in the
    public evaluation (total‑count normalisation → log1p).

    Parameters
    ----------
    X_raw : ndarray, shape (cells, genes)
        Original raw count matrix (ground truth).
    denoised : ndarray, shape (cells, genes)
        Denoised count matrix.
    mask : bool ndarray, same shape
        ``True`` for entries that were artificially masked (to be evaluated).

    Returns
    -------
    mse_mask : float
        Mean squared error on the masked entries.
    """
    # Build AnnData objects to reuse Scanpy's normalisation utilities
    ad_raw = anndata.AnnData(X=X_raw.copy())
    ad_den = anndata.AnnData(X=denoised.copy())

    sc.pp.normalize_total(ad_raw, target_sum=10000)
    sc.pp.log1p(ad_raw)
    sc.pp.normalize_total(ad_den, target_sum=10000)
    sc.pp.log1p(ad_den)

    # Both .X are now dense NumPy arrays
    raw_norm = np.asarray(ad_raw.X)
    den_norm = np.asarray(ad_den.X)

    # Compute MSE only on masked positions
    diff = raw_norm[mask] - den_norm[mask]
    return np.mean(diff ** 2)


def magic_denoise(
    X,
    *,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    beta: float = 0.9,
    min_val: float = 0.0,
    verbose: bool = False,
    grid_search: bool = True,
    mask_fraction: float = 0.02,
    knn_grid: Optional[List[int]] = None,
    t_grid: Optional[List[int]] = None,
    beta_grid: Optional[List[float]] = None,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC‑style diffusion.

    The function first optionally performs a tiny hyper‑parameter search on a
    randomly masked subset of the data (default 2 % of non‑zero entries).  The
    combination that yields the lowest masked MSE is then used to run the full
    diffusion on the complete matrix.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs,
    beta, min_val, verbose : see the original implementation.
    grid_search : bool, default True
        If True a small grid over ``knn`` and ``t`` (and optionally ``beta``)
        is evaluated on a held‑out mask.  Set to False to skip the search and
        use the values provided directly.
    mask_fraction : float in (0, 1), default 0.02
        Fraction of *non‑zero* entries to mask for the internal validation.
    knn_grid, t_grid, beta_grid : list or None
        Custom grids; if ``None`` a modest default grid is used.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (non‑negative, floating point).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert input to dense NumPy array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 1️⃣  If grid_search is requested, build a tiny mask and evaluate a few
    #     hyper‑parameter combinations.
    # ------------------------------------------------------------------
    if grid_search:
        rng = np.random.default_rng(random_state)

        # Identify non‑zero positions (those are the ones we can meaningfully mask)
        nz_mask = X_arr > 0
        nz_indices = np.flatnonzero(nz_mask)
        n_mask = max(1, int(mask_fraction * nz_indices.size))
        chosen = rng.choice(nz_indices, size=n_mask, replace=False)

        # Build a boolean mask of shape (cells, genes)
        mask = np.zeros_like(X_arr, dtype=bool)
        mask.flat[chosen] = True

        # Create a masked version of the data (set masked entries to zero)
        X_masked = X_arr.copy()
        X_masked[mask] = 0

        # ------------------------------------------------------------------
        # 2️⃣  Define search grids (tiny, to stay within the time budget)
        # ------------------------------------------------------------------
        if knn_grid is None:
            knn_grid = [8, 10, 12]
        if t_grid is None:
            t_grid = [2, 3]
        if beta_grid is None:
            beta_grid = [beta]   # keep the user‑provided beta unless a list is given

        best_params = dict(knn=knn, t=t, beta=beta)
        best_mse = np.inf

        # ------------------------------------------------------------------
        # 3️⃣  Loop over the grid, keep the best combination
        # ------------------------------------------------------------------
        for knn_cand in knn_grid:
            for t_cand in t_grid:
                for beta_cand in beta_grid:
                    denoised_candidate = _core_magic_denoise(
                        X_masked,
                        knn=knn_cand,
                        t=t_cand,
                        n_pca=n_pca,
                        solver=solver,
                        decay=decay,
                        knn_max=knn_max,
                        random_state=random_state,
                        n_jobs=n_jobs,
                        beta=beta_cand,
                        min_val=min_val,
                        verbose=False,
                    )
                    mse_candidate = _masked_mse(X_arr, denoised_candidate, mask)

                    if verbose:
                        print(
                            f"[grid] knn={knn_cand}, t={t_cand}, beta={beta_cand:.2f} → masked MSE={mse_candidate:.5f}"
                        )

                    if mse_candidate < best_mse:
                        best_mse = mse_candidate
                        best_params = dict(knn=knn_cand, t=t_cand, beta=beta_cand)

        if verbose:
            print("[magic_denoise] best hyper‑params found:", best_params)
            print("[magic_denoise] best masked MSE:", best_mse)

        # Use the best hyper‑parameters for the final run on the full matrix
        knn = best_params["knn"]
        t = best_params["t"]
        beta = best_params["beta"]

    # ------------------------------------------------------------------
    # 4️⃣  Final denoising on the FULL (unmasked) data
    # ------------------------------------------------------------------
    denoised = _core_magic_denoise(
        X_arr,
        knn=knn,
        t=t,
        n_pca=n_pca,
        solver=solver,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        beta=beta,
        min_val=min_val,
        verbose=verbose,
    )

    return denoised
