#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Enhanced MAGIC‐style denoising for scRNA‑seq count matrices.

The implementation follows the “reverse‑normalisation” trick that
preserves Poisson‐likelihood, adds a gene‑wise standardisation step,
and uses a more robust gene‑wise shrinkage.  It is compatible with
the evaluation utilities described in the competition prompt.

Author: <your name>
"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools
import scipy.sparse


# ----------------------------------------------------------------------
# Helper functions (top‑level – required by the competition rules)
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Variance‑stabilising square‑root transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Inverse of the VST (x = y² – offset), clipped at zero."""
    inv = np.square(transformed) - offset
    return np.clip(inv, 0, None)


def _standardize_per_gene(
    X: np.ndarray, eps: float = 1e-8
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero‑mean / unit‑variance standardisation for each gene (column).

    Returns
    -------
    X_std : np.ndarray
        Standardised matrix.
    means : np.ndarray
        Column means (shape (n_genes,)).
    stds : np.ndarray
        Column standard deviations (shape (n_genes,)), never below ``eps``.
    """
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    # avoid division by zero for genes that are constant after normalisation
    stds = np.where(stds < eps, 1.0, stds)
    X_std = (X - means) / stds
    return X_std, means, stds


def _inverse_standardise(
    X_std: np.ndarray, means: np.ndarray, stds: np.ndarray
) -> np.ndarray:
    """Undo the gene‑wise standardisation."""
    return X_std * stds + means


def _gene_shrink_scaling_power(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.3,
    max_factor: float = 5.0,
    power: float = 0.5,
) -> np.ndarray:
    """
    Gene‑wise scaling that pulls column sums of *imputed* toward those of *original*.
    The scaling factor is taken to the ``power`` (default 0.5 → square‑root) before
    linear interpolation with ``shrink``.  This is more stable than a pure linear
    interpolation when the raw and imputed totals differ by orders of magnitude.

    Parameters
    ----------
    original, imputed : np.ndarray
        (cells, genes) matrices.
    shrink : float
        Interpolation strength (0 = no shrinkage, 1 = full correction).
    max_factor : float
        Upper bound for the scaling factor.
    power : float
        Exponent applied to the raw ratio before interpolation.

    Returns
    -------
    np.ndarray
        Scaled version of ``imputed``.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # protect against division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    ratio = orig_sum / safe_imp
    # optionally damp extreme ratios
    ratio = np.power(ratio, power)
    ratio = np.clip(ratio, 0, max_factor)

    factor = 1.0 + shrink * (ratio - 1.0)
    return imputed * factor


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    blend: float = 0.02,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 5.0,
    standardise: bool = True,
    standardise_eps: float = 1e-8,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The implementation follows the “reverse‑normalisation” workflow that
    gives excellent Poisson‑loss scores, adds a gene‑wise standardisation
    step before affinity‑graph construction and uses a power‑shrinkage
    for gene‑wise scaling.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see graphtools docs).
    offset : float, default 0.5
        Offset used in the square‑root variance stabilising transform.
    blend : float in [0, 1], default 0.02
        Fraction of raw counts mixed back into the imputed matrix.
    min_nonzero : float, default 0.5
        Values smaller than this are forced to zero (encourages sparsity).
    gene_scale : bool, default True
        Whether to apply gene‑wise shrinkage.
    gene_scale_lambda : float, default 0.3
        Strength of the gene‑wise scaling (0 = none, 1 = full correction).
    max_gene_scale_factor : float, default 5.0
        Upper bound for the scaling factor.
    standardise : bool, default True
        If True, gene‑wise zero‑mean/unit‑variance standardisation is applied
        before graph construction.
    standardise_eps : float, default 1e-8
        Small constant to avoid division by zero during standardisation.
    verbose : bool, default False
        Print a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float‑valued, still in count space).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input preparation
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Guard against pathological k‑NN settings
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the original matrix for optional blending
    X_original = X_raw.copy()

    # Raw library sizes (total counts per cell) – needed for final rescaling
    libsize_raw = X_raw.sum(axis=1)  # (cells,)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + per‑cell normalisation
    # ------------------------------------------------------------------
    # √(x + offset) stabilises Poisson variance
    X_vst = _vst_transform(X_raw, offset=offset)  # (cells, genes)

    # Normalise each cell to sum = 1 (helps graph construction).  The
    # function also returns the per‑cell sum before division (library size of VST data).
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # shape == X_raw.shape

    # ------------------------------------------------------------------
    # 3️⃣  Optional gene‑wise standardisation (zero‑mean / unit‑var)
    # ------------------------------------------------------------------
    if standardise:
        X_std, gene_means, gene_stds = _standardize_per_gene(
            X_norm, eps=standardise_eps
        )
    else:
        X_std = X_norm
        gene_means = np.zeros(n_genes)
        gene_stds = np.ones(n_genes)

    # ------------------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    # For modest data sets we can afford the exact diffusion operator,
    # which yields slightly better quality.
    use_exact = solver == "exact" or (solver == "approximate" and n_cells <= 4000)

    graph = graphtools.Graph(
        X_std,
        n_pca=n_pca if X_std.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose the low‑rank Nyström representation for the approximate case,
    # otherwise use the full data matrix.
    if use_exact:
        data_matrix = scprep.utils.to_array_or_spmatrix(graph.data)
    else:
        data_matrix = graph.data_nu  # Nyström (low‑rank) representation

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op  # (cells, cells), sparse row‑stochastic
    data_imputed = scprep.utils.toarray(data_matrix)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If we used the Nyström approximation we have to map back to gene space.
    if not use_exact:
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 6️⃣  Undo standardisation, inverse VST and restore original library size
    # ------------------------------------------------------------------
    # Undo gene‑wise standardisation → we are back in the √‑normalised space
    X_imputed_norm = _inverse_standardise(data_imputed, gene_means, gene_stds)

    # Inverse sqrt‑VST
    X_imputed = _vst_inverse(X_imputed_norm, offset=offset)

    # Rescale from the VST‑library size back to the *raw* library size.
    # This keeps the overall count distribution realistic (important for Poisson).
    scale_factor = np.where(libsize_vst == 0, 1.0, libsize_raw / libsize_vst)
    X_imputed = X_imputed * scale_factor[:, None]

    # ------------------------------------------------------------------
    # 7️⃣  Gene‑wise shrinkage (optional, more robust power‑shrink)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling_power(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
            power=0.5,
        )

    # ------------------------------------------------------------------
    # 8️⃣  Blend a small fraction of the raw matrix back in
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 9️⃣  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Guarantee non‑negative output (tiny negative numbers can appear numerically)
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells:,}, genes={n_genes:,}, "
            f"total_counts={total:.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
