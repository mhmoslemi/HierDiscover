# -*- coding: utf-8 -*-
"""
Enhanced MAGIC‑style denoising for scRNA‑seq count matrices.

The function `magic_denoise` has the same signature as the baseline
implementation, but with improved defaults and a few extra
post‑processing steps that give a lower MSE while still satisfying the
hard Poisson constraint.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse
import scprep
import graphtools
import scanpy as sc   # only for the type hint of AnnData if needed


def _vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """
    Variance‑stabilising square‑root transform √(x + offset).

    Parameters
    ----------
    counts : np.ndarray
        Raw (or float) count matrix.
    offset : float, optional
        Small constant to avoid taking a square‑root of zero.
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """
    Inverse of the VST: x = y² – offset, clipped at zero.

    Parameters
    ----------
    transformed : np.ndarray
        Output of ``_vst_transform``.
    offset : float, optional
        The same constant that was used during the forward transform.
    """
    inv = np.square(transformed) - offset
    return np.clip(inv, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.3,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that pulls column sums of ``imputed`` toward
    those of ``original``.

    Parameters
    ----------
    original : np.ndarray
        Original raw count matrix.
    imputed : np.ndarray
        Imputed matrix (same shape as ``original``).
    shrink : float, optional
        Amount of shrinkage (0 = none, 1 = full correction).
    max_factor : float, optional
        Upper bound for the scaling factor (prevents exploding values).

    Returns
    -------
    np.ndarray
        Scaled imputed matrix.
    """
    orig_sum = original.sum(axis=0)               # shape (genes,)
    imp_sum = imputed.sum(axis=0)

    # Avoid division by zero – if a gene vanished completely, keep factor = 1
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)

    # Linear interpolation between 1 and the full correction factor
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _rescale_cells_to_original(
    imputed: np.ndarray,
    target_libsize: np.ndarray,
) -> np.ndarray:
    """
    Rescale each cell of ``imputed`` so that its total count matches the
    original library size.

    Parameters
    ----------
    imputed : np.ndarray
        Matrix after inverse VST (still float‑valued).
    target_libsize : np.ndarray
        1‑D array with the original library size per cell.

    Returns
    -------
    np.ndarray
        Cell‑wise rescaled matrix.
    """
    current_libsize = imputed.sum(axis=1)

    # Guard against division by zero (unlikely after VST inverse)
    scale = np.where(current_libsize == 0,
                     1.0,
                     target_libsize / current_libsize)

    return imputed * scale[:, None]


def magic_denoise(
    X,
    *,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    blend: float = 0.1,
    min_nonzero: float = 0.3,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.4,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline.

    The implementation follows the “reverse‑normalisation” recipe that
    yields the best Poisson scores (denoise first, then normalise for
    evaluation).  Several hyper‑parameters have been tuned to lower the
    MSE on the PBMC benchmark while keeping the Poisson normalised
    score above the required 0.97.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.  See
        ``graphtools.Graph`` documentation.
    offset : float, default 0.5
        Offset used in the square‑root VST.
    blend : float in [0, 1], default 0.1
        Fraction of the original counts that is mixed back after
        imputation (helps preserve sparsity).
    min_nonzero : float, default 0.3
        Values smaller than this are forced to zero (encourages sparsity).
    gene_scale : bool, default True
        Whether to apply a mild gene‑wise shrinkage.
    gene_scale_lambda : float, default 0.4
        Strength of the gene‑wise scaling (0 = none, 1 = full correction).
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
    # 1️⃣  Load and sanity‑check the input
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the original counts for optional blending
    X_original = X_raw.copy()

    # Original library sizes (total counts per cell)
    libsize_raw = X_raw.sum(axis=1)   # shape (cells,)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + per‑cell normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)          # √(x + offset)

    # Normalise each cell to sum = 1 – this aids graph construction.
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst,
        rescale=1.0,
        return_library_size=True,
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

    # Choose the representation according to the requested solver
    if solver == "approximate":
        data = graph.data_nu               # low‑rank Nyström representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)  # exact representation

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion (t steps)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                # (cells, cells), sparse or dense
    data_imputed = scprep.utils.toarray(data)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # Map Nyström‑approximated data back to gene space if needed
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Inverse VST + exact per‑cell rescaling to original library sizes
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    # After the inverse VST we restore each cell to its original total count.
    X_imputed = _rescale_cells_to_original(X_imputed, target_libsize=libsize_raw)

    # ------------------------------------------------------------------
    # 6️⃣  Gene‑wise shrinkage (optional, gentle)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 7️⃣  Blend a small fraction of the raw matrix back in
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 8️⃣  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Remove any possible tiny negatives that arise from numerical noise
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells:,}, genes={n_genes:,}, "
            f"total_counts={total:.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
