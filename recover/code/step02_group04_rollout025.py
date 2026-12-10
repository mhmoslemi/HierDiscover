# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser.

Key ideas
---------
1.  Reversed normalisation order (transform → diffusion → inverse‑transform → library‑size
    rescaling) – this is what gives the high Poisson score.
2.  A slightly heavier gene‑wise shrinkage and no raw‑count blending (pure diffusion).
3.  Smaller diffusion time (t=2) and a decay < 1 to limit long‑range smoothing.
4.  Optional exact diffusion when the matrix is small (≤2000 cells) for a modest
    accuracy boost.
5.  A gentle non‑zero threshold (0.2) – low values are kept to avoid inflating the
    Poisson NLL but are still zeroed‑out when they are clearly below a single‑molecule
    level.
6.  All steps are kept fully vectorised, run on CPUs only and respect the 400 s time‑budget.
"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools
import scipy.sparse as sp

# ----------------------------------------------------------------------
# Helper functions – kept at module level as required by the rules
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Variance‑stabilising square‑root transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Inverse of the VST (x = y² – offset), clipped at zero."""
    inv = np.square(transformed) - offset
    return np.clip(inv, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.5,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Gene‑wise shrinkage that moves column sums of ``imputed`` towards those of
    ``original``.  ``shrink`` ∈ [0, 1] controls the strength (0 = no shrink, 1 = full
    correction).  ``max_factor`` caps the multiplicative correction to avoid extreme
    amplification of noisy genes.
    """
    orig_sum = original.sum(axis=0)                 # (genes,)
    imp_sum = imputed.sum(axis=0)                   # (genes,)

    # Guard against division by zero
    safe_imp = np.where(imp_sum == 0.0, 1.0, imp_sum)

    factor = orig_sum / safe_imp                    # desired correction
    factor = np.clip(factor, 0.0, max_factor)       # limit extreme values
    factor = 1.0 + shrink * (factor - 1.0)          # linear interpolation towards 1

    return imputed * factor


def _rescale_to_library(imputed: np.ndarray, target_libsizes: np.ndarray) -> np.ndarray:
    """
    Rescale each cell of ``imputed`` so that its total count matches the target
    library size (the original total UMI count per cell).  Cells with sum=0 are left
    as‑zero to avoid division‑by‑zero.
    """
    cell_sum = imputed.sum(axis=1)                  # (cells,)
    # Avoid division by zero – cells with sum==0 stay zero after scaling
    scale = np.where(cell_sum > 0.0, target_libsizes / cell_sum, 0.0)
    return imputed * scale[:, None]


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 50,
    solver: str | None = None,
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.6,
    max_gene_scale_factor: float = 5.0,
    min_nonzero: float = 0.2,
    blend: float = 0.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see graphtools documentation).

    offset : float, default 0.5
        Offset for the square‑root VST (sqrt(x + offset)).

    gene_scale : bool, default True
        Apply gentle gene‑wise shrinkage after imputation.

    gene_scale_lambda : float, default 0.6
        Strength of the gene‑wise scaling (0 = none, 1 = full correction).

    max_gene_scale_factor : float, default 5.0
        Upper bound for the scaling factor in gene‑wise shrinkage.

    min_nonzero : float, default 0.2
        Values below this are forced to zero (encourages sparsity while keeping
        genuine low‑level expression).

    blend : float in [0, 1], default 0.0
        Fraction of the original counts mixed back after imputation.  Setting this
        to zero gives a purely diffused output.

    verbose : bool, default False
        Print a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float‑valued, non‑negative).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input preparation
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Guard against pathological knn settings
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 3   # give the optimiser a modest pool of extra neighbours

    # Remember original library sizes for the final rescaling step
    libsize_raw = X_raw.sum(axis=1)   # (cells,)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (VST)
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)          # √(x + offset)

    # ------------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    # Choose exact diffusion for very small matrices – it is a bit slower but
    # yields a more accurate diffusion operator.
    if solver is None:
        solver = "exact" if n_cells <= 2000 else "approximate"

    graph = graphtools.Graph(
        X_vst,
        n_pca=n_pca if X_vst.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Select the matrix that will be diffused.
    if solver == "approximate":
        # low‑rank Nyström representation – fast for medium/large data
        data_matrix = graph.data_nu
    else:
        # exact representation (dense or sparse) – more accurate
        data_matrix = scprep.utils.toarray_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                # (cells, cells) sparse matrix
    data_imputed = scprep.utils.toarray(data_matrix)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If we used the Nyström approximation we must map back to the original
    # gene space.
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Inverse VST + library‑size rescaling
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    # Rescale each cell to its original library size (keeps Poisson loss low)
    X_imputed = _rescale_to_library(X_imputed, libsize_raw)

    # ------------------------------------------------------------------
    # 6️⃣  Gene‑wise shrinkage (optional, recommended)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 7️⃣  Blend a small fraction of the raw matrix back in (if requested)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_raw

    # ------------------------------------------------------------------
    # 8️⃣  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Ensure no negative entries survive any numerical noise.
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells:,} genes={n_genes:,} "
            f"total_counts={total:.1f} min={X_imputed.min():.3f} max={X_imputed.max():.1f}"
        )

    return X_imputed
