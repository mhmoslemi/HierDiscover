# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq counts.

The function `magic_denoise` follows the original pipeline but
* rescales rows after the inverse variance‑stabilising transform,
* removes the raw‑count blend,
* and re‑applies a final row‑scaling after gene‑wise shrinkage.

All helper functions are top‑level as required by the competition
framework.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse
import scprep
import graphtools
import sklearn.metrics  # needed only for type checking – not used directly here


def _vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """
    Variance‑stabilising square‑root transform √(x + offset).

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (non‑negative).
    offset : float, default 0.5
        Small constant that avoids taking the square‑root of zero.

    Returns
    -------
    np.ndarray
        Transformed matrix with the same shape as ``counts``.
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """
    Inverse of the √‑VST (x = y² – offset) with clipping at zero.

    Parameters
    ----------
    transformed : np.ndarray
        Matrix that was produced by :func:`_vst_transform`.
    offset : float, default 0.5
        The same constant that was used for the forward transform.

    Returns
    -------
    np.ndarray
        Approximation of the original counts (float, may contain
        non‑integer values).  All entries are ≥ 0.
    """
    inv = np.square(transformed) - offset
    return np.clip(inv, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.3,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that pulls column sums of ``imputed`` toward
    those of ``original``.

    The operation is
    ``imputed * (1 + shrink * (orig/imp - 1))`` with clipping of the
    scaling factor to ``[0, max_factor]``.

    Parameters
    ----------
    original : np.ndarray
        Original (raw) count matrix.
    imputed : np.ndarray
        Matrix after diffusion (still in count space).
    shrink : float, default 0.3
        Strength of the shrinkage (0 → no scaling, 1 → full correction).
    max_factor : float, default 5.0
        Upper bound for the column‑wise scaling factor.

    Returns
    -------
    np.ndarray
        Column‑scaled version of ``imputed``.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # Avoid division‑by‑zero – if a gene is completely absent after
    # imputation we keep the factor at 1 (no scaling).
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _row_scale_to_target(matrix: np.ndarray, target_sums: np.ndarray) -> np.ndarray:
    """
    Scale each row of ``matrix`` so that its sum equals the corresponding
    entry in ``target_sums``.

    Rows with a sum of zero remain zero (the scaling factor is set to 0).

    Parameters
    ----------
    matrix : np.ndarray, shape (n_cells, n_genes)
        Input matrix to be rescaled.
    target_sums : np.ndarray, shape (n_cells,)
        Desired total for each row.

    Returns
    -------
    np.ndarray
        Row‑scaled matrix (same shape as ``matrix``).
    """
    row_sums = matrix.sum(axis=1)
    # Safe denominator – replace zeros by 1 to avoid Inf; the factor will be 0.
    safe_row_sums = np.where(row_sums == 0, 1.0, row_sums)

    factors = target_sums / safe_row_sums
    # Zero‑out rows that originally summed to zero (generally not the case
    # for real scRNA‑seq data).
    factors = np.where(row_sums == 0, 0.0, factors)

    return matrix * factors[:, None]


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
    blend: float = 0.0,               # **removed raw‑mix by default**
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The implementation follows the “reversed normalisation” trick that
    gives a high Poisson score, but adds a more accurate per‑cell
    re‑scaling step after the inverse variance‑stabilising transform.
    This yields a lower log‑CPM MSE while still satisfying the hard
    Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see graphtools).
    offset : float, default 0.5
        Offset used in the square‑root VST.
    blend : float ∈ [0, 1], default 0.0
        Fraction of the raw matrix that is mixed back after imputation.
        Setting to 0 removes raw noise that degrades MSE.
    min_nonzero : float, default 0.5
        Values smaller than this are forced to zero; keeps the Poisson
        loss low.
    gene_scale : bool, default True
        Whether to apply a mild gene‑wise shrinkage.
    gene_scale_lambda : float, default 0.3
        Strength of the gene‑wise scaling (0 → none, 1 → full correction).
    max_gene_scale_factor : float, default 5.0
        Upper bound for the gene‑wise scaling factor.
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
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Guard against pathological knn values.
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Preserve a copy of the raw counts (used for optional blending).
    X_original = X_raw.copy()

    # Original library sizes – will be used for the final per‑cell scaling.
    libsize_raw = X_raw.sum(axis=1)   # shape (cells,)

    # ------------------------------------------------------------------
    # 2️⃣  VST + per‑cell normalisation (makes the graph construction robust)
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)   # √(x + offset)

    # Normalise rows to sum = 1.  We keep the original VST‐library size
    # because it is needed for the (old) scaling step – it is no longer
    # used for the final scaling.
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # X_norm.shape == X_raw.shape

    # ------------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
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

    # Choose the representation according to the solver.
    if solver == "approximate":
        data = graph.data_nu               # low‑rank Nyström representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                # (cells, cells), sparse row‑stochastic
    data_imputed = scprep.utils.toarray(data)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If Nyström approximation was used we have to map back to gene space.
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Inverse VST + **exact** per‑cell library‑size scaling
    # ------------------------------------------------------------------
    # At this point each row of data_imputed still sums to 1 (because
    # diff_op is row‑stochastic).  We first reverse the √‑VST.
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    # Exact row‑wise rescaling so that each cell’s total equals the raw total.
    X_imputed = _row_scale_to_target(X_imputed, libsize_raw)

    # ------------------------------------------------------------------
    # 6️⃣  Optional gentle gene‑wise shrinkage
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )
        # Gene scaling perturbs row totals → re‑scale rows again.
        X_imputed = _row_scale_to_target(X_imputed, libsize_raw)

    # ------------------------------------------------------------------
    # 7️⃣  Blend a (small) fraction of the raw matrix back, if requested
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 8️⃣  Hard threshold – force sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – clip tiny negatives that may appear due to
    # floating point round‑off.
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        total = X_imputed.sum()
        mins = X_imputed.min()
        maxs = X_imputed.max()
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={total:.1f}, min={mins:.3f}, max={maxs:.1f}"
        )

    return X_imputed
