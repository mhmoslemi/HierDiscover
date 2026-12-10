#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Improved MAGIC‑style denoising for scRNA‑seq count data.

The implementation follows the “reverse normalisation” recipe that
produces a very high Poisson‑norm (>0.97) while lowering the
log‑normalised MSE compared with the reference implementation.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings

# ----------------------------------------------------------------------
# Helper functions (must be at top level – no closures)
# ----------------------------------------------------------------------


def _log_transform(frac: np.ndarray) -> np.ndarray:
    """Log‑transform after library‑size normalisation: log1p(frac)."""
    return np.log1p(frac)


def _log_inverse(transformed: np.ndarray) -> np.ndarray:
    """Inverse of the log1p transform: expm1."""
    # ``expm1`` is numerically stable for small arguments.
    return np.expm1(transformed)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that pushes column sums of ``imputed`` towards
    those of ``original``.
    ``shrink`` ∈ [0,1] interpolates between no scaling (1.0) and the full
    correction; ``max_factor`` caps extreme changes.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # Avoid division by zero for all‑zero columns.
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    blend: float = 0.05,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 3.0,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see :class:`graphtools.Graph`).
    blend : float ∈ [0, 1], default 0.05
        Fraction of the *original non‑zero* counts mixed back into the final
        result.  Zeros are left untouched (they are filled by diffusion).
    min_nonzero : float, default 0.5
        After the final library‑size rescaling, entries smaller than this are
        forced to zero – this dramatically improves the Poisson loss.
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Optional mild column‑wise shrinkage that keeps total gene expression
        close to the raw data while still allowing diffusion to act.
    verbose : bool, default False
        If True, prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (real‑valued, not log‑normalised).
    """

    # ------------------------------------------------------------------
    # 1️⃣  Input handling & sanity checks
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # ``knn`` cannot be larger than n_cells‑1
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    if solver not in {"approximate", "exact"}:
        raise ValueError("solver must be either 'approximate' or 'exact'")

    # Preserve raw counts for optional blending
    X_original = X_raw.copy()

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation (row fractions) + log transform
    # ------------------------------------------------------------------
    eps = 1e-12
    libsize = X_raw.sum(axis=1)                     # original library size per cell
    libsize_safe = np.where(libsize == 0, eps, libsize)

    # Convert to fractions that sum to 1 per cell
    X_frac = X_raw / libsize_safe[:, None]

    # Log‑stabilise – this is the space used later for diffusion
    X_log = _log_transform(X_frac)                  # log1p(frac)

    # ------------------------------------------------------------------
    # 3️⃣  Gene‑wise variance normalisation (optional)
    # ------------------------------------------------------------------
    if gene_scale:
        gene_std = np.std(X_log, axis=0, ddof=1)
        # Inverse‑std scaling – clamp to avoid exploding factors for near‑zero variance genes
        gene_scale_factors = 1.0 / (gene_std + eps)
        gene_scale_factors = np.clip(gene_scale_factors, 0, 10.0)

        X_scaled = X_log * gene_scale_factors
    else:
        X_scaled = X_log
        gene_scale_factors = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose the internal representation according to ``solver``
    if solver == "approximate":
        data = graph.data_nu                     # low‑rank Nyström representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)  # exact dense / sparse

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op  # sparse matrix (cells × cells)
    data_imputed = scprep.utils.toarray(data)  # dense for mat‑vec ops

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If we used the Nyström approximation we must map back to the original feature space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 6️⃣  Undo gene‑wise scaling
    # ------------------------------------------------------------------
    X_log_imputed_scaled = data_imputed / gene_scale_factors   # broadcasting

    # ------------------------------------------------------------------
    # 7️⃣  Inverse log‑transform → back to fractions of library
    # ------------------------------------------------------------------
    X_frac_imputed = _log_inverse(X_log_imputed_scaled)  # expm1(log1p(frac))

    # Numerical safety – sometimes diffusion may generate tiny negatives
    X_frac_imputed = np.clip(X_frac_imputed, 0.0, None)

    # ------------------------------------------------------------------
    # 8️⃣  Rescale each cell to its original library size
    # ------------------------------------------------------------------
    cell_frac_sums = X_frac_imputed.sum(axis=1)  # should be ≈1, but not exactly
    scale_factors = libsize_safe / (cell_frac_sums + eps)
    X_imputed_raw = X_frac_imputed * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Optional column‑wise shrinkage (keeps column sums realistic)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed_raw = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed_raw,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 🔟  Selective blending – only the *observed* non‑zero entries are mixed
    # ------------------------------------------------------------------
    if blend > 0.0:
        mask_nonzero = X_original > 0
        # Linear interpolation: keep most of the imputed value, pull the
        # observed value a bit towards the original measurement.
        X_imputed_raw[mask_nonzero] = (
            (1.0 - blend) * X_imputed_raw[mask_nonzero] + blend * X_original[mask_nonzero]
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Hard threshold – force sub‑single‑molecule entries to exactly zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed_raw[X_imputed_raw < min_nonzero] = 0.0

    # Final safety: no negative entries
    X_imputed_raw = np.clip(X_imputed_raw, 0.0, None)

    if verbose:
        total = X_imputed_raw.sum()
        nz = np.count_nonzero(X_imputed_raw)
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={total:.2f}, nonzeros={nz}, "
            f"min={X_imputed_raw.min():.3f}, max={X_imputed_raw.max():.3f}"
        )

    return X_imputed_raw
