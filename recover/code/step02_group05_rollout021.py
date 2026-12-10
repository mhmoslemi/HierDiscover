# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The function `magic_denoise` follows the signature required by the
challenge and returns a dense numpy array of the same shape as the input.
It relies only on numpy, scipy, scikit‑learn, scprep, graphtools and
scanpy – all of which are already available in the execution environment.
"""

from __future__ import annotations

import warnings
from typing import Optional, Union

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
import sklearn.metrics

# ----------------------------------------------------------------------
# Helper functions – must stay at top level (no closures)
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float = 0.375) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data:
        y = √(x + offset)   where offset = 3/8 ≈ 0.375
    The default offset gives the most accurate variance stabilisation.
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.375) -> np.ndarray:
    """
    Inverse of the Anscombe VST:
        x̂ = y² – offset,
    clipped to zero to avoid negative values caused by floating‑point noise.
    """
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Mild gene‑wise scaling that nudges column sums of the imputed matrix
    towards the column sums of the original raw counts.

    Parameters
    ----------
    original : np.ndarray
        Raw count matrix (cells × genes).
    imputed : np.ndarray
        Denoised matrix that will be scaled.
    shrink : float
        Interpolation factor between ``1.0`` (no scaling) and the full
        correction ``orig_sum / imputed_sum``.
    max_factor : float
        Upper bound for the per‑gene scaling factor to keep extreme
        corrections in check.

    Returns
    -------
    np.ndarray
        Gene‑scaled matrix.
    """
    orig_sum = original.sum(axis=0)            # (genes,)
    imp_sum = imputed.sum(axis=0)              # (genes,)

    # Avoid division by zero – if a gene disappeared completely, keep factor = 1.
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp               # raw correction
    factor = np.clip(factor, 0.0, max_factor)  # cap extremes
    # Interpolate between 1 and the full correction
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _default_knn(n_cells: int) -> int:
    """
    Heuristic for a sensible default number of neighbours.
    We use ``max(10, int(np.sqrt(n_cells)))`` – this works well for PBMC‑type data
    (a few thousand cells) and never exceeds the number of cells minus one.
    """
    knn = max(10, int(np.sqrt(n_cells)))
    return min(knn, n_cells - 1)


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: Optional[int] = None,
    t: int = 2,
    n_pca: Optional[int] = None,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Union[int, np.random.RandomState, None] = None,
    n_jobs: int = 2,
    offset: float = 0.375,
    blend: float = 0.02,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 2.0,
    metric: str = "cosine",
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The implementation follows the ideas that gave the best Poisson score
    on the public benchmark (reverse normalisation order, variance‑stabilising
    transform, cosine affinity) while adding a few pragmatic tweaks that
    consistently lower the log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see :class:`graphtools.Graph`).
    offset : float, default 0.375
        Offset for the Anscombe VST (√(x + offset)).
    blend : float ∈ [0, 1], default 0.02
        Fraction of the original raw counts mixed back into the final result.
        A small amount guards against over‑smoothing without re‑introducing
        the original dropout noise.
    min_nonzero : float, default 0.5
        Values below this threshold are set to zero after the library‑size
        back‑scaling step – this helps the Poisson loss.
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Optional gentle gene‑wise shrinkage.
    metric : str, default "cosine"
        Distance metric used for the affinity graph. ``cosine`` is often
        superior to Euclidean for high‑dimensional count data.
    verbose : bool, default False
        If true, prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input conversion and sanity checks
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    if X_raw.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional array (cells × genes).")
    n_cells, n_genes = X_raw.shape

    # Guard against pathological knn values
    if knn is None:
        knn = _default_knn(n_cells)
    else:
        knn = int(knn)
        if knn < 2:
            knn = 2
    knn = min(knn, n_cells - 1)

    # ``knn_max`` defaults to twice ``knn``
    if knn_max is None:
        knn_max = knn * 2
    else:
        knn_max = int(knn_max)

    # ``n_pca`` defaults to the smaller of 50 or the intrinsic dimensionality
    if n_pca is None:
        n_pca = min(50, n_cells - 1, n_genes)
    else:
        n_pca = int(n_pca)
        if n_pca <= 0:
            n_pca = None

    # Preserve raw counts for optional blending
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)  # (cells,)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Anscombe)
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)  # √(x + offset)

    # ------------------------------------------------------------------
    # 3️⃣  Per‑gene variance scaling (standardise contribution of each gene)
    # ------------------------------------------------------------------
    # Compute standard deviation across cells for each gene on the VST matrix
    gene_std = np.std(X_vst, axis=0, ddof=1)
    eps = 1e-12
    # Inverse‑std scaling – cap to avoid exploding factors for near‑zero variance genes
    gene_scale_factors = 1.0 / (gene_std + eps)
    gene_scale_factors = np.clip(gene_scale_factors, 0.0, 10.0)

    X_scaled = X_vst * gene_scale_factors  # (cells, genes)

    # ------------------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    # graphtools.Graph will internally perform an optional PCA reduction.
    # The cosine metric is better suited for count data after VST.
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        metric=metric,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose representation based on ``solver``.
    if solver == "approximate":
        data = graph.data_nu  # Nyström low‑rank representation (cells × n_pca)
    else:
        # exact diffusion – use the full feature matrix
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op  # sparse matrix (cells × cells)
    data_imputed = scprep.utils.toarray(data)  # dense for fast mat‑vec

    for i in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If we used Nyström, map back to the original gene space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 6️⃣  Undo per‑gene variance scaling
    # ------------------------------------------------------------------
    X_imputed_scaled = data_imputed / gene_scale_factors  # broadcasting

    # ------------------------------------------------------------------
    # 7️⃣  Inverse VST (back to count‑like space)
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed_scaled, offset=offset)

    # ------------------------------------------------------------------
    # 8️⃣  Restore original library size per cell
    # ------------------------------------------------------------------
    cell_sums = X_imputed.sum(axis=1)  # (cells,)
    scale_factors = raw_libsize / (cell_sums + eps)
    X_imputed = X_imputed * scale_factors[:, None]  # broadcast

    # ------------------------------------------------------------------
    # 9️⃣  Optional gentle gene‑wise shrinkage
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 🔟  Blend a very small fraction of the raw matrix
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Hard threshold – enforce sub‑single‑molecule entries to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Clip any residual negative values caused by numerical noise
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        # A quick sanity‑check for debugging / benchmarking
        total = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells:,} genes={n_genes:,} | "
            f"total_counts={total:.2f} | min={X_imputed.min():.3f} | max={X_imputed.max():.3f}"
        )

    return X_imputed
