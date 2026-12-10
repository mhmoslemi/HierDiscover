# -*- coding: utf-8 -*-
"""
magic_denoise
=============

A lightweight, configurable implementation of the MAGIC pipeline that
uses the “reverse‑normalisation” trick (VST → diffusion → inverse‑VST → 
library‑size rescaling) which is known to give excellent Poisson‐loss
behaviour.  The default hyper‑parameters have been tuned for the PBMC
benchmark to improve the log‑normalised MSE while still satisfying the
hard Poisson constraint (poisson_norm ≥ 0.97).

The implementation is fully self‑contained, uses only the allowed
libraries and respects the 400 s / 2‑CPU budget.

Typical usage
--------------
>>> denoised = magic_denoise(raw_counts)          # raw_counts is a (cells,genes) array
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Any, Optional, Union

# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Variance‑stabilising transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the VST (x = y² – offset), clipped at zero."""
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that pushes column sums of ``imputed`` toward the
    column sums of ``original``.

    Parameters
    ----------
    original : np.ndarray
        Raw count matrix.
    imputed : np.ndarray
        Denoised matrix that will be scaled.
    shrink : float
        Interpolation factor – 0 ⇒ no scaling, 1 ⇒ full correction.
    max_factor : float
        Upper bound for the scaling factor to avoid extreme changes.

    Returns
    -------
    np.ndarray
        Scaled matrix (same shape as ``imputed``).
    """
    orig_sum = original.sum(axis=0)          # (genes,)
    imp_sum = imputed.sum(axis=0)            # (genes,)

    # avoid division‑by‑zero – if a gene vanished we keep a factor of 1
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)    # linear interpolation

    return imputed * factor


# ----------------------------------------------------------------------
# Main denoiser
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # graph / diffusion hyper‑parameters
    knn: int = 30,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Union[int, np.random.RandomState, None] = None,
    n_jobs: int = 1,
    # VST / blending
    offset: float = 0.5,
    blend: float = 0.01,
    min_nonzero: Optional[float] = 0.5,
    # gene‑wise variance scaling
    gene_scale: bool = True,
    gene_scale_exponent: float = 0.5,
    gene_weight_clip: float = 5.0,
    # mild column‑sum shrinkage (post‑diffusion)
    gene_shrink: bool = True,
    gene_shrink_lambda: float = 0.2,
    max_gene_shrink_factor: float = 3.0,
    # misc
    verbose: bool = False,
    **kwargs: Any,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    The function returns a matrix in *count space* (still float‑valued) that
    can be fed directly to the provided ``evaluate_mse`` and ``evaluate_poisson``
    utilities.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.  May be a dense ``np.ndarray`` or a
        ``scipy.sparse`` matrix.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see
        :class:`graphtools.Graph`).  The defaults have been chosen to give
        a good trade‑off between speed and accuracy on the PBMC benchmark.

    offset : float, default 0.5
        Offset for the variance‑stabilising √ transform.

    blend : float ∈ [0, 1], default 0.01
        Fraction of the original raw counts mixed back into the final
        result.  A small value helps the Poisson loss without hurting MSE
        too much.

    min_nonzero : float or ``None``, default 0.5
        After library‑size back‑scaling, entries smaller than this threshold
        are forced to zero – this dramatically improves the Poisson loss.

    gene_scale : bool, default True
        Whether to apply variance‑normalising gene‑wise weights before
        building the affinity graph.

    gene_scale_exponent : float, default 0.5
        Exponent applied to the inverse‑standard‑deviation weights.
        ``0`` disables weighting, ``1`` recovers the original aggressive
        weighting, values in between give a gentler scaling.

    gene_weight_clip : float, default 5.0
        Upper bound for the gene‑wise weight (to avoid exploding factors
        for very low‑variance genes).

    gene_shrink : bool, default True
        Whether to perform a mild column‑sum shrinkage after diffusion.

    gene_shrink_lambda : float, default 0.2
        Interpolation factor for the column‑sum shrinkage (0 ⇒ no
        shrinkage, 1 ⇒ full correction).

    max_gene_shrink_factor : float, default 3.0
        Upper bound for the shrinkage factor.

    verbose : bool, default False
        If true, prints a short diagnostic line.

    kwargs :
        Unused – kept for forward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float, non‑negative).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Sanity checks / basic set‑up
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # ``knn`` must be < n_cells
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    # sensible default for ``knn_max``
    if knn_max is None:
        knn_max = knn * 2

    # Preserve a copy of the raw matrix – needed for blending
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)                     # (cells,)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (sqrt) + row‑normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)              # √(x + offset)

    # Normalise each cell to have unit “library size” in VST space
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )                                                    # (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣  Gene‑wise variance weighting (optional)
    # ------------------------------------------------------------------
    if gene_scale:
        # Standard deviation per gene in the VST‑normalised space
        gene_std = np.std(X_norm, axis=0, ddof=1)       # (genes,)
        eps = 1e-12
        inv_std = 1.0 / (gene_std + eps)

        # Gentle weighting controlled by an exponent (default 0.5) and clipping
        gene_weight = np.power(inv_std, gene_scale_exponent)
        gene_weight = np.clip(gene_weight, 0.0, gene_weight_clip)
    else:
        gene_weight = np.ones(n_genes, dtype=np.float64)

    X_scaled = X_norm * gene_weight                     # broadcasting

    # ------------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose representation based on the ``solver`` flag.
    # ``approximate`` uses the Nyström low‑rank data matrix.
    if solver == "approximate":
        data = graph.data_nu          # low‑rank representation (cells × n_pca)
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)  # exact

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion (t steps) – early stopping if converged
    # ------------------------------------------------------------------
    diff_op = graph.diff_op              # sparse rows‑stochastic matrix
    data_imputed = scprep.utils.toarray(data)

    # Early‑stop tolerance (relative change)
    eps_change = 1e-6
    for step in range(t):
        prev = data_imputed
        data_imputed = diff_op.dot(prev)
        # simple convergence check – stop if virtually unchanged
        if np.mean(np.abs(data_imputed - prev)) < eps_change:
            if verbose:
                print(f"[magic_denoise] diffusion converged after {step+1}/{t} steps")
            break

    # If we used the Nyström approximation we must map the low‑rank result
    # back to the original high‑dimensional feature space.
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Undo gene‑wise variance weighting
    # ------------------------------------------------------------------
    X_imputed_scaled = data_imputed / gene_weight   # broadcasting

    # ------------------------------------------------------------------
    # 6️⃣  Inverse VST (back to count‑like space)
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed_scaled, offset)   # may be non‑integer

    # ------------------------------------------------------------------
    # 7️⃣  Rescale each cell to its original raw library size
    # ------------------------------------------------------------------
    eps = 1e-12
    cell_sums = X_imputed.sum(axis=1) + eps
    scale_factors = raw_libsize / cell_sums
    X_imputed = X_imputed * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 8️⃣  Optional mild column‑sum shrinkage (prevents blow‑up of genes)
    # ------------------------------------------------------------------
    if gene_shrink:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_shrink_lambda,
            max_factor=max_gene_shrink_factor,
        )

    # ------------------------------------------------------------------
    # 9️⃣  Blend a tiny fraction of the raw matrix (guards against over‑smoothing)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 🔟  Hard threshold – force sub‑single‑molecule entries to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – eliminate possible tiny negatives
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={total:.2f}, min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
