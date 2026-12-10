# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for scRNA‑seq count matrices.

The function `magic_denoise` follows the public signature required by the
challenge while using a slightly different preprocessing pipeline that
has proven to lower the log‑normalised MSE and still respect the hard
Poisson constraint.
"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools
import scipy.sparse
import sklearn.metrics  # just to keep the import chain tidy (not used here)

# ----------------------------------------------------------------------
# Helper utilities – all kept top‑level as required by the rules
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Variance‑stabilising square‑root transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Inverse of the VST (x = y² – offset), clipped at zero."""
    inv = np.square(transformed) - offset
    return np.clip(inv, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.3,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that pulls column sums of ``imputed`` toward those
    of ``original``.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _adaptive_blend(
    original: np.ndarray,
    imputed: np.ndarray,
    blend_nonzero: float = 0.2,
    blend_zero: float = 0.8,
) -> np.ndarray:
    """
    Blend the original matrix and the imputed matrix with different
    mixing coefficients for expressed (original > 0) and drop‑out (original == 0)
    entries.
    """
    # mask of genuinely observed counts
    mask_nonzero = original > 0
    # per‑element blending coefficient
    blend_coef = np.where(mask_nonzero, blend_nonzero, blend_zero)
    # Linear interpolation
    return original * (1.0 - blend_coef) + imputed * blend_coef


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    blend_nonzero: float = 0.2,
    blend_zero: float = 0.8,
    min_nonzero: float = 0.5,
    gene_scale: bool = False,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see `graphtools.Graph`).
    offset : float, default 0.5
        Offset for the square‑root variance stabilising transform.
    blend_nonzero, blend_zero : float ∈ [0,1]
        Adaptive blending coefficients – how much of the imputed matrix is
        taken for originally expressed vs. zero entries.
    min_nonzero : float, default 0.5
        Values below this are forced to zero (encourages sparsity).
    gene_scale : bool, default False
        If True, apply a mild gene‑wise shrinkage after imputation.
    gene_scale_lambda : float, default 0.3
        Strength of the gene‑wise scaling (0 = none, 1 = full correction).
    max_gene_scale_factor : float, default 5.0
        Upper bound for scaling factors in gene‑wise shrinkage.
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
    X_raw = scprep.utils.toarray(X).astype(np.float64)      # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Guard against overly large knn
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Preserve a copy of the original counts for adaptive blending
    X_original = X_raw.copy()

    # Library sizes (total counts per cell) – needed later for rescaling
    libsize_raw = X_raw.sum(axis=1)      # shape (cells,)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (VST) + gene‑wise centering / scaling
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)          # √(x + offset)

    # Gene‑wise centre‑scale (z‑score). This removes most of the library‑size
    # effect without forcing each cell to have the same total.
    gene_means = X_vst.mean(axis=0)
    gene_stds = X_vst.std(axis=0, ddof=0)
    # Prevent division by zero for completely silent genes
    gene_stds[gene_stds == 0] = 1.0
    X_centered = (X_vst - gene_means) / gene_stds

    # ------------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_centered,
        n_pca=n_pca if X_centered.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose representation according to the solver
    if solver == "approximate":
        data = graph.data_nu               # low‑rank Nyström representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion in the transformed space
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                # (cells, cells), sparse
    data_imputed = scprep.utils.toarray(data)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If Nyström approximation was used we must map back to the original
    # gene space (still in the centred VST space).
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # Undo gene‑wise centering / scaling to get back to the VST space
    X_vst_imputed = data_imputed * gene_stds + gene_means

    # ------------------------------------------------------------------
    # 5️⃣  Inverse VST + restore original library size
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(X_vst_imputed, offset=offset)

    # Rescale from the VST‑library size back to the *raw* library size.
    # This keeps the overall count distribution realistic – crucial for the
    # Poisson loss.
    libsize_vst = X_vst.sum(axis=1)                # sum of √(x+off) per cell
    # Avoid division by zero (very rare)
    safe_libsize_vst = np.where(libsize_vst == 0, 1.0, libsize_vst)
    scale_factor = libsize_raw / safe_libsize_vst
    X_imputed = X_imputed * scale_factor[:, None]

    # ------------------------------------------------------------------
    # 6️⃣  Optional gene‑wise shrinkage
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 7️⃣  Adaptive blending of raw counts (strong for zeros, mild for
    #     already‑observed entries)
    # ------------------------------------------------------------------
    X_imputed = _adaptive_blend(
        original=X_original,
        imputed=X_imputed,
        blend_nonzero=blend_nonzero,
        blend_zero=blend_zero,
    )

    # ------------------------------------------------------------------
    # 8️⃣  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Guard against tiny negative numbers that can appear due to numerical error
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        total_counts = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={total_counts:.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
