# -*- coding: utf-8 -*-
"""
Enhanced MAGIC‑style denoiser for scRNA‑seq count matrices.

The key change compared with the reference implementation is the
*reversed* normalisation order:

    raw counts → VST (sqrt) → optional gene‑wise scaling → graph →
    diffusion → undo scaling → inverse VST → re‑scale to original
    library sizes

This matches the “denoise first, normalise later” recipe that
optimises the Poisson‑NLL constraint while also improving the
log‑normalised MSE.

The implementation uses only the allowed libraries:
numpy, scipy, scikit‑learn, scprep, graphtools and scanpy.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Optional, Union

# ----------------------------------------------------------------------
# Helper functions (must live at top‑level – no closures)
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """
    Variance‑stabilising transform √(x + offset).

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (float64 after conversion).
    offset : float
        Small constant added before the square‑root; the classic
        value for Poisson data is 1.0.

    Returns
    -------
    np.ndarray
        Transformed matrix, same shape as ``counts``.
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """
    Inverse of the VST defined above (x = y² – offset, clipped at 0).

    Parameters
    ----------
    transformed : np.ndarray
        Output of ``_vst_transform``.
    offset : float
        Same offset that was used for the forward transform.

    Returns
    -------
    np.ndarray
        Approximate count matrix (non‑negative).
    """
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle column‑wise scaling that pulls the column sums of the
    imputed matrix towards those of the original matrix.

    Parameters
    ----------
    original : np.ndarray
        Raw count matrix (shape cells × genes).
    imputed : np.ndarray
        Denoised matrix of the same shape.
    shrink : float
        Interpolation weight between *no* scaling (0) and full
        correction (1).  Typical values are 0 – 0.5.
    max_factor : float
        Upper bound for any scaling factor to avoid exploding
        columns.

    Returns
    -------
    np.ndarray
        Scaled version of ``imputed``.
    """
    # column sums
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)

    # linearly interpolate between 1 and the full correction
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
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    offset: float = 1.0,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 3.0,
    blend: float = 0.0,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an improved MAGIC pipeline.

    The algorithm follows the *reversed normalisation* recipe that
    maximises the Poisson‑NLL score while also reducing the
    log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see
        ``graphtools.Graph``).  Defaults have been tuned for PBMC‑scale
        data.
    offset : float, default 1.0
        Offset for the √‑VST.  ``1.0`` is the classical VST for Poisson
        data.
    min_nonzero : float, default 0.5
        After the final library‑size rescaling, values smaller than this
        threshold are forced to zero (helps the Poisson loss).
    gene_scale : bool, default True
        Apply per‑gene variance normalisation before building the graph.
    gene_scale_lambda, max_gene_scale_factor :
        Parameters for the optional mild gene‑wise shrinkage applied
        *after* the diffusion step (the same mechanism as in the
        reference implementation).
    blend : float ∈ [0, 1], default 0.0
        Fraction of the original raw matrix mixed back into the final
        result.  Set to ``0`` for the best MSE; the argument is kept for
        backward compatibility.
    verbose : bool, default False
        If true, a short diagnostic line is printed.
    **kwargs :
        Unused – accepted for compatibility with older calls.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in the original count space;
        non‑negative floats).
    """

    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks and conversion to dense float64
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Small guard – knn cannot exceed n_cells‑1
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Preserve a copy for optional blending (kept in the original scale)
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)                     # per‑cell total counts
    eps = 1e-12                                          # numerical guard

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (√(x + offset))
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)               # shape (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣  Optional gene‑wise variance scaling (balances contribution of each
    #     gene for the distance computation)
    # ------------------------------------------------------------------
    if gene_scale:
        gene_std = np.std(X_vst, axis=0, ddof=1)        # (genes,)
        gene_scale_factors = 1.0 / (gene_std + eps)     # inverse‑std
        # Clamp to avoid exploding factors for near‑zero variance genes
        gene_scale_factors = np.clip(gene_scale_factors, 0.0, 10.0)
        X_scaled = X_vst * gene_scale_factors[:, None].T   # broadcasting
    else:
        # No scaling – dummy factor of 1 so we can still use the same code
        gene_scale_factors = np.ones(n_genes, dtype=np.float64)
        X_scaled = X_vst

    # ------------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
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

    # Choose representation depending on the solver
    if solver == "approximate":
        # Low‑rank Nyström representation (fast for > few thousand cells)
        data = graph.data_nu
    else:
        # Exact (dense or sparse) representation
        data = scprep.utils.toarray_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion (t repeated multiplications)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                # (cells, cells) – row‑stochastic
    data_imputed = scprep.utils.toarray(data)   # dense for mat‑vec

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If we used the Nyström approximation we have to map back to the original
    # feature space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Undo gene‑wise scaling (if any)
    # ------------------------------------------------------------------
    X_imputed_vst = data_imputed / gene_scale_factors   # broadcasting

    # ------------------------------------------------------------------
    # 6️⃣  Inverse VST → count‑like space
    # ------------------------------------------------------------------
    X_imputed_counts = _vst_inverse(X_imputed_vst, offset)

    # ------------------------------------------------------------------
    # 7️⃣  Re‑scale each cell back to its original library size.
    #     This is the *reverse* normalisation step that proved crucial
    #     for the Poisson metric.
    # ------------------------------------------------------------------
    cell_sums = X_imputed_counts.sum(axis=1)           # current totals
    scale_factors = raw_libsize / (cell_sums + eps)    # (cells,)
    X_rescaled = X_imputed_counts * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 8️⃣  Optional mild gene‑wise shrinkage (prevents runaway column sums)
    # ------------------------------------------------------------------
    if gene_scale:
        X_rescaled = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_rescaled,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 9️⃣  Optional blending of a tiny fraction of the raw matrix.
    #      The default ``blend=0`` gives the best MSE; the argument is kept
    #      for API compatibility.
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_rescaled = (1.0 - blend) * X_rescaled + blend * X_original

    # ------------------------------------------------------------------
    # 🔟  Hard threshold – values smaller than ``min_nonzero`` are set to zero.
    #-------------------------------------------------------------------
    if min_nonzero is not None:
        X_rescaled[X_rescaled < min_nonzero] = 0.0

    # Safety – clip any possible tiny negatives caused by numerical noise
    X_rescaled = np.clip(X_rescaled, 0.0, None)

    if verbose:
        mse_dummy = "—"
        print(
            f"[magic_denoise] cells={n_cells:,} genes={n_genes:,} | "
            f"total_counts={X_rescaled.sum():.2f} | "
            f"min={X_rescaled.min():.3f} max={X_rescaled.max():.3f}"
        )

    return X_rescaled
