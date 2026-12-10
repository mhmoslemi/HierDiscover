# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for scRNA‑seq count matrices.

The implementation removes the library‑size normalisation step before diffusion
(“reverse normalisation”), uses a larger PCA space, a slightly shorter diffusion
time and a stronger gene‑wise shrinkage.  All steps are fully vectorised and
run on CPU only.

Author:  OpenAI ChatGPT (expert in computational biology)
"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools
import anndata
import sklearn.metrics
import scipy.sparse as sp
from typing import Optional, Tuple, Union

# ----------------------------------------------------------------------
# Helper functions (must stay at top‑level)
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """
    Anscombe‑type variance stabilising transform:  sqrt(x + offset).

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts, shape (cells, genes).
    offset : float
        Small constant (default 3/8) that makes the transform unbiased for
        Poisson‐distributed data.

    Returns
    -------
    np.ndarray
        Transformed matrix of the same shape.
    """
    # Using float64 to avoid any overflow/under‑flow during sqrt.
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """
    Inverse of the Anscombe VST:  x = y² – offset, clipped at zero.

    Parameters
    ----------
    transformed : np.ndarray
        Matrix after VST, shape (cells, genes).
    offset : float
        Same constant that was used in the forward transform.

    Returns
    -------
    np.ndarray
        Approximate counts (still float, non‑negative).
    """
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle column‑wise scaling that nudges gene totals of ``imputed`` toward those
    of ``original``.

    Parameters
    ----------
    original, imputed : np.ndarray
        Shape (cells, genes). ``original`` should be the raw count matrix.
    shrink : float in [0, 1]
        0 → no scaling, 1 → full correction to match original column sums.
    max_factor : float
        Upper bound on the scaling factor to avoid exploding values.

    Returns
    -------
    np.ndarray
        Rescaled ``imputed`` matrix.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # Avoid division by zero – if a gene is completely missing after diffusion,
    # keep its scaling factor at 1 (no change).
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)

    # Interpolate between “do nothing” (factor = 1) and full correction.
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _scale_genes_vst(
    vst: np.ndarray,
    max_factor: float = 10.0,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Scale each gene by the inverse of its VST standard deviation
    (variance‑stabilising scaling).  The scaling factor is clipped to
    ``max_factor`` to avoid blowing up low‑variance genes.

    Parameters
    ----------
    vst : np.ndarray
        VST‑transformed matrix, shape (cells, genes).
    max_factor : float, optional
        Upper bound for the scaling factor (default = 10).
    eps : float, optional
        Small constant for numerical stability.

    Returns
    -------
    scaled : np.ndarray
        Scaled VST matrix, same shape as ``vst``.
    scale_factors : np.ndarray
        1‑D array of length ``genes`` containing the scaling factors that were
        applied (useful for the inverse operation).
    """
    gene_std = np.std(vst, axis=0, ddof=1)
    scale_factors = 1.0 / (gene_std + eps)
    scale_factors = np.clip(scale_factors, 0.0, max_factor)

    scaled = vst * scale_factors[None, :]
    return scaled, scale_factors


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "exact",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Union[int, np.random.RandomState, None] = None,
    n_jobs: int = 2,
    offset: float = 3.0 / 8.0,
    blend: float = 0.0,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_shrink: float = 0.5,
    max_gene_scale_factor: float = 10.0,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline that
    respects the “reverse normalisation” order (denoise → library‑size normalise).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).  The function returns a dense
        ``np.ndarray`` of the same shape.
    knn : int, default 30
        Number of nearest neighbours for the affinity graph.
    t : int, default 3
        Diffusion time (number of matrix multiplications with the diffusion
        operator).  A smaller ``t`` reduces oversmoothing.
    n_pca : int, default 100
        Dimensionality of the internal PCA used for neighbour search.  A larger
        value preserves more biological signal.
    solver : {"exact", "approximate"}, default "exact"
        Whether to use the exact diffusion operator (default) or the Nyström
        approximation.
    decay : float, default 0.5
        Exponential decay used for the kernel.
    knn_max : int | None, optional
        Upper bound on the number of neighbours examined during the exact
        knn search.  If ``None`` it defaults to ``2 * knn``.
    random_state : int | np.random.RandomState | None, optional
        Seed for reproducible graph construction.
    n_jobs : int, default 2
        Number of threads used by ``graphtools``.
    offset : float, default 3/8
        Offset for the Anscombe VST.
    blend : float ∈ [0, 1], default 0.0
        Fraction of the raw matrix that is mixed back into the final result.
        Setting this to 0 removes the “blend‑raw” safeguard and usually improves
        MSE when the diffusion is well‑behaved.
    min_nonzero : float, default 0.5
        Values below this threshold are forced to zero after the final
        library‑size rescaling (helps the Poisson loss).
    gene_scale : bool, default True
        If True, perform gentle column‑wise shrinkage after diffusion.
    gene_scale_shrink : float ∈ [0, 1], default 0.5
        Strength of the column‑wise shrinkage (higher → gene totals closer to
        the raw counts).
    max_gene_scale_factor : float, default 10.0
        Upper bound for the per‑gene scaling factor used in the shrinkage step.
    verbose : bool, default False
        Print a short diagnostic line when ``True``.
    **kwargs
        Additional keyword arguments are ignored (kept for backward compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float, non‑negative).  The matrix is still in
        count‑space; downstream code normally normalises it again.
    """
    # --------------------------------------------------------------
    # 1️⃣  Load data and basic sanity checks
    # --------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # dense matrix
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the original counts for optional blending and for the
    # gene‑wise shrinkage step later on.
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)  # per‑cell library sizes (total UMI counts)

    # --------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Anscombe) – no row‑normalisation
    # --------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)  # √(x + offset)

    # --------------------------------------------------------------
    # 3️⃣  Gene‑wise scaling (inverse of per‑gene VST std)
    # --------------------------------------------------------------
    if gene_scale:
        X_scaled, gene_scale_factors = _scale_genes_vst(
            X_vst, max_factor=max_gene_scale_factor
        )
    else:
        X_scaled = X_vst
        gene_scale_factors = np.ones(n_genes, dtype=np.float64)

    # --------------------------------------------------------------
    # 4️⃣  Build the cell‑cell affinity graph (MAGIC)
    # --------------------------------------------------------------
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

    diff_op = graph.diff_op

    # Choose the data matrix that will be diffused.
    if solver == "approximate":
        # Low‑rank Nyström representation.
        data = graph.data_nu
    else:
        # Exact diffusion works on the full (scaled) feature matrix.
        data = scprep.utils.toarray(graph.data)

    # --------------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # --------------------------------------------------------------
    imputed = data
    for _ in range(t):
        imputed = diff_op.dot(imputed)

    # --------------------------------------------------------------
    # 6️⃣  Undo gene‑wise scaling
    # --------------------------------------------------------------
    X_imputed_scaled = imputed / gene_scale_factors[None, :]

    # --------------------------------------------------------------
    # 7️⃣  Inverse variance‑stabilising transform → back to count‑like space
    # --------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed_scaled, offset)

    # --------------------------------------------------------------
    # 8️⃣  Rescale each cell to its original library size
    # --------------------------------------------------------------
    eps = 1e-12
    cell_sums = X_imputed.sum(axis=1)
    scale_factors = raw_libsize / (cell_sums + eps)
    X_imputed = X_imputed * scale_factors[:, None]

    # --------------------------------------------------------------
    # 9️⃣  Gentle gene‑wise shrinkage (keeps column totals realistic)
    # --------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_shrink,
            max_factor=max_gene_scale_factor,
        )

    # --------------------------------------------------------------
    # 🔟  Optional blending of a small fraction of the raw matrix
    # --------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Hard threshold – force sub‑single‑molecule entries to zero
    # --------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – remove any tiny negative values that may appear
    # due to floating‑point round‑off.
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        total_counts = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells:,d}, genes={n_genes:,d}, "
            f"total_counts={total_counts:.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
