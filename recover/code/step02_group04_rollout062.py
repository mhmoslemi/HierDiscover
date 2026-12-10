# -*- coding: utf-8 -*-
"""
Enhanced MAGIC‑style denoising for scRNA‑seq count matrices.

The function `magic_denoise` takes a raw count matrix `X` (cells × genes) and
returns a denoised matrix in the same shape.  It follows the proven
reversed‑normalisation workflow while adding a few tweaks that usually improve
the MSE without breaking the Poisson‑loss constraint.

Author:  OpenAI‑ChatGPT
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import sklearn.metrics

# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """
    Variance‑stabilising square‑root transform.

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (non‑negative).
    offset : float, optional
        Small constant added to avoid a zero gradient at x = 0.
        Default = 0.5 (the classical MAGIC offset).

    Returns
    -------
    np.ndarray
        sqrt(counts + offset)
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """
    Inverse of the square‑root VST (x = y² – offset), clipped at zero.

    Parameters
    ----------
    transformed : np.ndarray
        Result of ``_vst_transform``.
    offset : float, optional
        Same offset used for the forward transform.

    Returns
    -------
    np.ndarray
        Approximate raw counts (float, non‑negative).
    """
    inv = np.square(transformed) - offset
    return np.clip(inv, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.2,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that moves column sums of ``imputed`` toward those
    of ``original``.

    Parameters
    ----------
    original : np.ndarray
        Original raw count matrix.
    imputed : np.ndarray
        Imputed matrix (same shape as ``original``).
    shrink : float, optional
        Strength of the shrinkage (0 = no correction, 1 = full correction).
        Typical values 0.1‑0.3.  Default = 0.2.
    max_factor : float, optional
        Upper bound for the scaling factor to avoid exploding values.
        Default = 5.0.

    Returns
    -------
    np.ndarray
        Scaled imputed matrix.
    """
    # Column (gene) sums
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # Prevent division by zero – if a gene vanished after imputation, keep
    # the original value.
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)

    # Interpolate between 1 (no change) and the full correction factor.
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    blend: float = 0.0,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.2,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters.  The defaults have
        been tuned for the PBMC benchmark.

    offset : float, default 0.5
        Offset used in the square‑root variance‑stabilising transform.

    blend : float in [0, 1], default 0.0
        Fraction of the original matrix that is mixed back after imputation.
        The original MAGIC uses a small blend; we keep ``0.0`` because the
        per‑cell library‑size correction already preserves raw signal.

    min_nonzero : float, default 0.5
        Values smaller than this are forced to zero (helps Poisson loss).

    gene_scale : bool, default True
        Whether to apply a mild gene‑wise shrinkage that aligns column sums
        with the original matrix.

    gene_scale_lambda : float, default 0.2
        Strength of the gene‑wise scaling (0 = none, 1 = full correction).

    max_gene_scale_factor : float, default 5.0
        Upper bound for the scaling factor used during gene‑wise scaling.

    verbose : bool, default False
        Print a short one‑line diagnostic when ``True``.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float‑valued, still in count space).
    """
    # --------------------------------------------------------------
    # 1️⃣  Input preparation
    # --------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Guard against pathological k‑NN choices
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Store the original library sizes (row sums) – needed for the final
    # “reverse normalisation”.
    libsize_raw = X_raw.sum(axis=1)  # shape (cells,)

    # --------------------------------------------------------------
    # 2️⃣  Variance stabilising transform + per‑cell normalisation
    # --------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)  # √(x + offset)

    # Normalise each cell to unit sum (helps graph construction).  Also keep
    # the original VST library size for later rescaling.
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # X_norm rows sum to 1

    # --------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
    # --------------------------------------------------------------
    # ``n_pca`` may be larger than the number of genes – supply ``None`` in that
    # case to skip PCA.
    pca_dim = n_pca if X_norm.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_norm,
        n_pca=pca_dim,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
        solver=solver,
    )

    # --------------------------------------------------------------
    # 4️⃣  Diffusion on the normalised VST space
    # --------------------------------------------------------------
    # ``graph.diff_op`` is the (row‑stochastic) diffusion operator.
    # We diffuse the already normalised VST matrix directly.
    imputed_norm = X_norm
    for _ in range(t):
        # Sparse × dense multiplication – the result is dense.
        imputed_norm = graph.diff_op.dot(imputed_norm)

    # --------------------------------------------------------------
    # 5️⃣  Return from VST space to raw count space
    # --------------------------------------------------------------
    # At this point each row of ``imputed_norm`` still sums to 1.  Multiply
    # by the original VST library size (per‑cell) to obtain values that are on
    # the same scale as the original square‑root transformed data.
    imputed_vst_scaled = imputed_norm * libsize_vst[:, None]

    # Inverse VST → approximate raw counts.
    imputed_raw = _vst_inverse(imputed_vst_scaled, offset=offset)

    # The diffused matrix will in general not preserve the exact raw library
    # size of each cell.  Rescale each cell so its total matches the original
    # library size.  This guarantees the overall sum of the denoised matrix is
    # identical to that of the input – a crucial factor for a good Poisson
    # loss.
    cell_sum = imputed_raw.sum(axis=1)
    # Avoid division by zero (cells that became all‑zero after diffusion)
    safe_cell_sum = np.where(cell_sum == 0, 1.0, cell_sum)
    scale_factor = libsize_raw / safe_cell_sum
    X_imputed = imputed_raw * scale_factor[:, None]

    # --------------------------------------------------------------
    # 6️⃣  Optional gene‑wise shrinkage
    # --------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # --------------------------------------------------------------
    # 7️⃣  Optional blending with the raw matrix (default = 0)
    # --------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_raw

    # --------------------------------------------------------------
    # 8️⃣  Hard threshold – push sub‑single‑molecule values to zero
    # --------------------------------------------------------------
    if min_nonzero is not None and min_nonzero > 0.0:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Final safeguard: no negative entries should survive.
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        total_counts = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={total_counts:.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
