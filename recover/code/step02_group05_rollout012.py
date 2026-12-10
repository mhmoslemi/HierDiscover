# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for single‑cell RNA‑seq count matrices.
The function `magic_denoise` follows the required signature and can be
directly imported into the evaluation script.

Author: <your‑name>
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import scanpy as sc
import graphtools
from typing import Optional, Union


# ----------------------------------------------------------------------
# Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------
def _anscombe_transform(counts: np.ndarray, offset: float = 0.375) -> np.ndarray:
    """
    Variance‑stabilising transform for (approximately) Poisson data:
        y = sqrt(x + offset)

    The classic Anscombe constant is 3/8 ≈ 0.375.
    """
    return np.sqrt(counts + offset)


def _anscombe_inverse(transformed: np.ndarray, offset: float = 0.375) -> np.ndarray:
    """
    Inverse of the Anscombe transform:
        x = y**2 - offset, clipped at zero.
    """
    return np.clip(np.square(transformed) - offset, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.1,
    max_factor: float = 2.0,
) -> np.ndarray:
    """
    Mild gene‑wise scaling that pulls column sums of `imputed` towards those
    of `original`.

    Parameters
    ----------
    original, imputed : np.ndarray, shape (cells, genes)
        Original raw counts and the denoised matrix.
    shrink : float in [0, 1]
        Interpolation factor between “no scaling’’ (0) and the full
        correction (1).  Small values keep the correction gentle.
    max_factor : float
        Upper bound for the scaling factor to avoid pathological blow‑up.

    Returns
    -------
    np.ndarray
        Rescaled `imputed` matrix.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division by zero – if a gene vanished after imputation we keep it unchanged
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)

    # interpolate between identity and full correction
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    offset: float = 0.375,
    blend: float = 0.0,
    min_nonzero: Optional[float] = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.1,
    max_gene_scale_factor: float = 2.0,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see `graphtools.Graph`).
    offset : float, default 0.375
        Offset for the Anscombe VST ( √(x + offset) ).
    blend : float ∈ [0, 1], default 0.0
        Fraction of the original raw counts mixed back into the final result.
        Setting this to 0 removes the raw‑count “guard‑rail’’ that can increase MSE.
    min_nonzero : float or None, default 0.5
        After rescaling to the original library size, values below this
        threshold are forced to zero (helps the Poisson loss).  Set to ``None``
        to disable the threshold.
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Gentle gene‑wise shrinkage applied after the diffusion step.
        ``gene_scale=False`` disables the whole step.
    verbose : bool, default False
        Print a short diagnostic line when True.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count‑like space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling & sanity checks
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        # The k‑NN graph cannot have more neighbours than cells‑1
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Preserve a copy of the raw matrix for the optional blending step
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)                # sum of raw counts per cell

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (+ library‑size normalisation)
    # ------------------------------------------------------------------
    # Anscombe VST
    X_vst = _anscombe_transform(X_raw, offset=offset)     # √(x + offset)

    # Normalise each cell to unit sum – this creates a comparable “library size’’ for the VST space
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )                                                       # shape (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣  Optional gene‑wise variance scaling (used only to build the graph)
    # ------------------------------------------------------------------
    if gene_scale:
        # Compute a per‑gene scaling factor that equalises gene contributions
        gene_std = np.std(X_norm, axis=0, ddof=1)
        eps = 1e-12
        gene_scale_factors = 1.0 / (gene_std + eps)
        # Clip extreme values that would otherwise dominate the affinity matrix
        gene_scale_factors = np.clip(gene_scale_factors, 0, 10.0)
        X_scaled = X_norm * gene_scale_factors
    else:
        gene_scale_factors = np.ones(n_genes, dtype=np.float64)
        X_scaled = X_norm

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

    # Choose the internal representation required by the diffusion solver
    if solver == "approximate":
        data = graph.data_nu               # low‑rank Nyström representation (cells × d)
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)  # exact dense/sparse version

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion – we average the embeddings over `t` steps (reduces over‑smoothing)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                     # (cells, cells) – sparse stochastic matrix
    data_current = scprep.utils.toarray(data)   # dense for matrix‑vector product

    if t <= 0:
        data_imputed = data_current
    else:
        # accumulate the embeddings from each diffusion step
        accumulator = np.zeros_like(data_current)
        for _ in range(t):
            data_current = diff_op.dot(data_current)
            accumulator += data_current
        data_imputed = accumulator / float(t)

    # If we used the Nyström approximation, map back to the original gene space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Undo gene‑wise variance scaling (if it was applied)
    # ------------------------------------------------------------------
    X_imputed_scaled = data_imputed / gene_scale_factors   # broadcasting division

    # ------------------------------------------------------------------
    # 6️⃣  Inverse Anscombe transform – back to a count‑like space
    # ------------------------------------------------------------------
    X_imputed = _anscombe_inverse(X_imputed_scaled, offset=offset)

    # ------------------------------------------------------------------
    # 7️⃣  Rescale each cell to its original raw library size
    # ------------------------------------------------------------------
    eps = 1e-12
    cell_sums = X_imputed.sum(axis=1)                     # current totals per cell
    scale_factors = raw_libsize / (cell_sums + eps)       # avoid division by zero
    X_imputed = X_imputed * scale_factors[:, None]        # broadcast across genes

    # ------------------------------------------------------------------
    # 8️⃣  Gentle gene‑wise shrinkage (pull column sums back towards the raw data)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 9️⃣  Optional blending of a tiny fraction of the raw matrix
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 🔟  Hard threshold – force sub‑single‑molecule entries to zero (helps Poisson loss)
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – clip any negative values that might have emerged
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={total:.2f}, min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
