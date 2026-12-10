# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The implementation follows the guidelines in the prompt and adds the
Anscombe VST, reversed normalisation order and a few tuned defaults.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import sklearn.metrics
import scprep
import graphtools
import anndata
from typing import Any, Optional, Union

# ----------------------------------------------------------------------
# Helper functions (all top‑level – no closures / lambdas)
# ----------------------------------------------------------------------


def _anscombe_transform(counts: np.ndarray, offset: float = 3 / 8) -> np.ndarray:
    """
    Anscombe variance–stabilising transform for Poisson data.

    y = 2 * sqrt(x + offset)

    Parameters
    ----------
    counts : array‑like, shape (n_cells, n_genes)
        Raw integer counts (non‑negative).
    offset : float, default 3/8
        Small constant that makes the transform unbiased for very low counts.

    Returns
    -------
    transformed : np.ndarray, same shape as ``counts``
        Square‑root transformed data.
    """
    return 2.0 * np.sqrt(counts + offset)


def _anscombe_inverse(transformed: np.ndarray, offset: float = 3 / 8) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform.

    x = (y / 2)^2 - offset

    Results are clipped at zero to avoid negative counts.

    Parameters
    ----------
    transformed : array‑like
        Data that has been produced by ``_anscombe_transform``.
    offset : float, default 3/8
        Same offset that was used for the forward transform.

    Returns
    -------
    counts : np.ndarray
        Approximate count values (still in the original count scale).
    """
    restored = np.square(transformed * 0.5) - offset
    return np.clip(restored, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Mild, gene‑wise shrinkage that pushes column sums of ``imputed`` toward those
    of ``original``.

    Parameters
    ----------
    original : np.ndarray
        Raw count matrix.
    imputed : np.ndarray
        Denoised matrix before shrinkage.
    shrink : float in [0, 1]
        0 → no shrinkage, 1 → full correction of column sums.
    max_factor : float
        Upper bound on how much a column sum may be inflated.

    Returns
    -------
    scaled : np.ndarray
        Gene‑wise scaled matrix.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division by zero for genes that became completely zero after imputation
    safe_imp = np.where(imp_sum == 0.0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _median_absolute_deviation(x: np.ndarray, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    """
    Compute the median absolute deviation (MAD) along a given axis.

    The MAD is a robust estimator of scale; we add a tiny epsilon to avoid
    division by zero downstream.

    Parameters
    ----------
    x : np.ndarray
        Input array.
    axis : int, default 0
        Axis over which to compute the MAD.
    eps : float, default 1e-12
        Small constant added to the result.

    Returns
    -------
    mad : np.ndarray
    """
    med = np.median(x, axis=axis, keepdims=True)
    mad = np.median(np.abs(x - med), axis=axis) + eps
    return mad


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 1,
    offset: float = 3 / 8,            # anscombe offset
    blend: float = 0.02,               # blend raw counts back in (smaller than before)
    min_nonzero: float = 0.0,          # threshold for forced zeros (0 → disabled)
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.2,    # less aggressive shrinkage
    max_gene_scale_factor: float = 2.0,
    verbose: bool = False,
    **_: Any,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    The algorithm follows the steps:

    1.  Anscombe variance‑stabilising transform (√(x + offset) scaled by 2).
    2.  Optional robust gene‑wise scaling (inv‑MAD) that balances feature
        contributions.
    3.  Build a k‑NN affinity graph (GRAPHTOOLS) on the transformed data –
        **no library‑size normalisation is performed before diffusion**.
    4.  Apply diffusion for ``t`` steps.
    5.  Undo gene scaling and the Anscombe transform.
    6.  Rescale each cell back to its original library size.
    7.  Optional mild gene‑wise shrinkage toward the raw column sums.
    8.  Optional tiny blend of the raw matrix.
    9.  Optional hard‑thresholding of sub‑single‑molecule entries.
    10. Return a dense ``np.ndarray`` of the same shape as the input.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).
    offset : float, default 3/8
        Offset used in the Anscombe VST.
    blend : float ∈ [0, 1], default 0.02
        Fraction of the original raw counts mixed back into the final result.
    min_nonzero : float, default 0.0
        Values below this threshold are set to zero after the library‑size
        back‑scaling step.  ``0`` disables the hard threshold.
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Gentle gene‑wise shrinkage to keep column sums close to the raw data.
    verbose : bool, default False
        If true, prints a short diagnostic line.
    **_ : optional extra kwargs (silently ignored for forward compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in the original count space).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks & deterministic RNG handling
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    if random_state is None:
        rng = np.random.default_rng()
    elif isinstance(random_state, (int, np.integer)):
        rng = np.random.default_rng(int(random_state))
    else:
        # Assume already a RandomState‑like object
        rng = random_state

    # Preserve raw matrix for optional blending
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)  # original per‑cell library sizes
    eps = 1e-12

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (Anscombe)
    # ------------------------------------------------------------------
    X_vst = _anscombe_transform(X_raw, offset=offset)   # shape (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣  Optional gene‑wise robust scaling (inv‑MAD)
    # ------------------------------------------------------------------
    if gene_scale:
        # Median absolute deviation is robust to outliers and zero‑inflation
        gene_mad = _median_absolute_deviation(X_vst, axis=0, eps=eps)
        # Inverse‑MAD scaling – clip to avoid exploding factors for ultra‑low variance genes
        gene_scale_factors = np.clip(1.0 / gene_mad, 0.0, 10.0)
        X_scaled = X_vst * gene_scale_factors
    else:
        gene_scale_factors = np.ones(n_genes, dtype=np.float64)
        X_scaled = X_vst

    # ------------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC core)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rng,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Pick the data representation according to the solver
    if solver == "approximate":
        data = graph.data_nu  # low‑rank Nyström representation
    else:
        # Exact representation (dense or sparse)
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion (t steps)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                          # (cells, cells) – sparse
    data_imputed = scprep.utils.toarray(data)        # work in dense format

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If we used the Nyström approximation we must map back to feature space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Undo gene scaling
    # ------------------------------------------------------------------
    X_imputed_scaled = data_imputed / gene_scale_factors  # broadcasting

    # ------------------------------------------------------------------
    # 6️⃣  Inverse VST → back to count‑like space
    # ------------------------------------------------------------------
    X_imputed = _anscombe_inverse(X_imputed_scaled, offset=offset)

    # Numerical safety – eliminate tiny negatives before re‑scaling
    X_imputed = np.clip(X_imputed, 0.0, None)

    # ------------------------------------------------------------------
    # 7️⃣  Rescale each cell to its original library size
    # ------------------------------------------------------------------
    cell_sums = X_imputed.sum(axis=1)
    scale_factors = raw_libsize / (cell_sums + eps)
    X_imputed = X_imputed * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 8️⃣  Optional gentle gene‑wise shrinkage (pull column sums toward raw)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 9️⃣  Optional tiny blend of the raw matrix (guards against over‑smoothing)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 🔟  Hard threshold – force sub‑single‑molecule entries to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None and min_nonzero > 0.0:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Final safety net
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        # Simple sanity‑check output
        mse_dummy = "—"
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
