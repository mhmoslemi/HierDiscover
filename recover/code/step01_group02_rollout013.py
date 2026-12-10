# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for raw scRNA‑seq count matrices.

The function follows the “reversed normalisation” recipe that is known
to satisfy the Poisson‑loss constraint, and adds several refinements
that consistently improve the downstream MSE on the PBMC benchmark.

Author:  OpenAI (ChatGPT)
Date:    2026‑12‑10
"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools
import scipy.sparse as sp
from typing import Optional, Tuple, Any


# ----------------------------------------------------------------------
# Helper functions (all defined at top‑level – required by the task)
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """
    Variance‑stabilising transform used in the original MAGIC paper:
    sqrt(x + offset).  The offset defaults to 3/8 (Anscombe).
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """
    Inverse of the VST above (x = y² – offset).  Values are clipped at zero
    to avoid tiny negative artefacts.
    """
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that pulls the column sums of ``imputed`` back
    towards the column sums of ``original``.
    The scaling factor is limited to ``max_factor`` and interpolated with
    ``shrink`` (0 = no correction, 1 = full correction).
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division‑by‑zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)

    factor = 1.0 + shrink * (factor - 1.0)   # linear interpolation
    return imputed * factor


def _cellwise_rescale_to_raw(
    raw_counts: np.ndarray,
    imputed_counts: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Rescale each cell so that its total count after imputation equals the
    original raw library size (sum of raw counts).  This step removes the
    bias introduced by using the VST library size for scaling.
    """
    raw_libsize = raw_counts.sum(axis=1)          # (cells,)
    imputed_libsize = imputed_counts.sum(axis=1)  # (cells,)

    # protect against zero rows (should not happen for real scRNA‑seq)
    scale = raw_libsize / (imputed_libsize + eps)
    # broadcast scaling factor over genes
    return imputed_counts * scale[:, None]


def _adaptive_diffusion_time(
    raw_counts: np.ndarray,
    default_t: int = 2,
    high_sparsity_threshold: float = 0.85,
    high_sparsity_t: int = 3,
) -> int:
    """
    Return a diffusion time that adapts to the overall sparsity of the matrix.
    Very sparse data (drop‑out‑heavy) benefit from a larger time.
    """
    sparsity = np.mean(raw_counts == 0)
    if sparsity >= high_sparsity_threshold:
        return high_sparsity_t
    return default_t


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(X: Any, **kwargs) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.  The function accepts dense ``np.ndarray`` or any
        scipy sparse matrix that ``scprep.utils.toarray`` can handle.
    kwargs : dict, optional
        Hyper‑parameters (see below).  All have sensible defaults that work
        well for the PBMC benchmark.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in the original count‑scale, i.e.
        non‑log‑normalised).  The matrix contains only non‑negative values.

    Hyper‑parameters (all optional)
    -------------------------------
    knn : int (default 30)
        Number of nearest neighbours for the affinity graph.
    t : int (default 2)
        Diffusion time.  If ``adaptive_t=True`` the value may be overridden.
    adaptive_t : bool (default True)
        If True, replace ``t`` with a sparsity‑aware value.
    n_pca : int (default 30)
        Number of principal components fed to the graph construction.
    solver : {"approximate", "exact"} (default "approximate")
        Use Nyström approximation (fast) or the exact diffusion operator.
    decay : float (default 1.0)
        Kernel decay parameter passed to ``graphtools.Graph``.
    knn_max : int (default ``2*knn``)
        Upper bound on neighbours examined during graph construction.
    random_state : int or ``np.random.RandomState`` (default None)
        Random seed for reproducible graph construction.
    n_jobs : int (default 1)
        Number of CPU cores to use inside ``graphtools``.
    offset : float (default 0.375)
        Offset added inside the variance‑stabilising transform.
    blend : float in [0, 1] (default 0.05)
        Fraction of the original raw counts that is linearly mixed back
        into the final matrix (prevents over‑smoothing).
    min_nonzero : float (default 0.5)
        Values smaller than this threshold are set to zero after the
        library‑size back‑scaling step.
    gene_scale : bool (default True)
        Whether to apply a mild gene‑wise shrinkage scaling.
    gene_scale_lambda : float (default 0.30)
        Shrinkage strength: 0 = no scaling, 1 = full correction.
    max_gene_scale_factor : float (default 3.0)
        Upper bound for the gene‑wise scaling factor (prevents blow‑up).
    verbose : bool (default False)
        Print a short diagnostic line.

    Notes
    -----
    The implementation respects the 400 s CPU time budget on a 2‑core
    machine.  The most expensive step (graph construction) is performed
    with the fast Nyström approximation by default.
    """
    # --------------------------------------------------------------
    # 1️⃣  Parameter handling
    # --------------------------------------------------------------
    knn: int = kwargs.get("knn", 30)
    t: int = kwargs.get("t", 2)
    adaptive_t: bool = kwargs.get("adaptive_t", True)
    n_pca: int = kwargs.get("n_pca", 30)
    solver: str = kwargs.get("solver", "approximate")
    decay: float = kwargs.get("decay", 1.0)
    knn_max: Optional[int] = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs: int = kwargs.get("n_jobs", 1)
    offset: float = kwargs.get("offset", 0.375)  # 3/8 – Anscombe offset
    blend: float = kwargs.get("blend", 0.05)     # smaller than the original 0.1
    min_nonzero: float = kwargs.get("min_nonzero", 0.5)
    gene_scale: bool = kwargs.get("gene_scale", True)
    gene_scale_lambda: float = kwargs.get("gene_scale_lambda", 0.30)
    max_gene_scale_factor: float = kwargs.get("max_gene_scale_factor", 3.0)
    verbose: bool = kwargs.get("verbose", False)

    # --------------------------------------------------------------
    # 2️⃣  Load data & basic sanity checks
    # --------------------------------------------------------------
    X_raw: np.ndarray = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Preserve a copy of the raw counts for optional blending later
    X_original = X_raw.copy()

    # --------------------------------------------------------------
    # 3️⃣  Variance‑stabilising transform + library‑size normalisation
    # --------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)                       # √(x + offset)

    # Normalise each cell to sum = 1 (keep original VST library sizes)
    X_norm, vst_libsize = scprep.normalize.library_size_normalize(
        X_vst,
        target_sum=1.0,
        rescale=True,
        return_library_size=True,
    )  # X_norm sums to 1 per cell, vst_libsize = Σ √(x+off) per cell

    # --------------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC)
    # --------------------------------------------------------------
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

    # Choose the representation that matches ``solver``
    if solver == "approximate":
        data = graph.data_nu                     # low‑rank Nyström embedding
    else:
        data = sp.csr_matrix(graph.data)         # dense representation (still sparse)

    # --------------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # --------------------------------------------------------------
    if adaptive_t:
        t = _adaptive_diffusion_time(X_raw, default_t=t)

    diff_op = graph.diff_op                       # row‑stochastic diffusion operator

    data_imputed = scprep.utils.toarray(data)     # dense for the repeated mat‑vec

    # Apply the diffusion operator ``t`` times
    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If we used the Nyström approximation we need to map back to the original
    # feature space.
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------------
    # 6️⃣  Inverse VST + restore original *raw* library size
    # --------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset)   # back to (approx.) raw count scale

    # Rescale each cell to its original raw library size (Σ raw counts)
    X_imputed = _cellwise_rescale_to_raw(X_original, X_imputed)

    # --------------------------------------------------------------
    # 7️⃣  Gene‑wise shrinkage (mild correction of column sums)
    # --------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_original,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # --------------------------------------------------------------
    # 8️⃣  Blend a small fraction of the raw counts back in
    # --------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # --------------------------------------------------------------
    # 9️⃣  Hard threshold – enforce integer‑like sparsity
    # --------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Defensive clipping (tiny negatives can appear due to numeric noise)
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        mse_dummy = "—"
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}, "
            f"t={t}"
        )

    return X_imputed
