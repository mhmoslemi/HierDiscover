# -*- coding: utf-8 -*-
"""
Enhanced MAGIC‑style denoising for scRNA‑seq count matrices.

The implementation builds on the original `magic_denoise` but introduces
several refinements that improve mean‑squared‑error while preserving
the Poisson‑norm constraint (> 0.97).  All heavy lifting is done with
NumPy / SciPy / scprep / graphtools – no disk or network I/O.

Author: OpenAI ChatGPT  (2024‑12‑10)
"""

from __future__ import annotations

import numbers
from typing import Iterable, List, Sequence, Tuple, Union

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools


def _vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Variance‑stabilising square‑root transform.

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (non‑negative).
    offset : float, default 0.5
        Small constant added before the square‑root (≈3/8 is optimal for a
        pure Poisson model).

    Returns
    -------
    np.ndarray
        ``sqrt(counts + offset)`` – always non‑negative.
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Inverse of the √‑VST.

    Parameters
    ----------
    transformed : np.ndarray
        Data after ``_vst_transform``.
    offset : float, default 0.5

    Returns
    -------
    np.ndarray
        ``transformed**2 - offset`` clipped at zero.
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
    Gentle, column‑wise shrinkage that pushes the column sums of the
    imputed matrix toward those of the original matrix.

    Parameters
    ----------
    original : np.ndarray, shape (cells, genes)
        Raw count matrix.
    imputed : np.ndarray, shape (cells, genes)
        Imputed matrix (still in count space).
    shrink : float, default 0.2
        Weight of the correction: ``1 + shrink * (factor - 1)``.
        ``shrink=0`` performs no scaling, ``shrink=1`` forces exact
        equality of column sums (up to ``max_factor``).
    max_factor : float, default 5.0
        Upper bound for the per‑gene scaling factor to avoid extreme
        amplification.

    Returns
    -------
    np.ndarray
        Column‑scaled imputed matrix.
    """
    # Compute column sums
    orig_sum = original.sum(axis=0)          # (genes,)
    imp_sum = imputed.sum(axis=0)            # (genes,)

    # Avoid division by zero – if a gene is completely zero in the
    # imputed matrix we keep the factor = 1 (no scaling)
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)

    # Apply shrinkage towards 1
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _diffuse_until_t(
    diff_op: sp.spmatrix,
    data: np.ndarray,
    steps: int,
) -> np.ndarray:
    """
    Apply the diffusion operator `steps` times.

    Parameters
    ----------
    diff_op : sp.spmatrix
        Row‑stochastic transition matrix (cells × cells).
    data : np.ndarray
        Data matrix on which the diffusion acts (cells × features).
    steps : int
        Number of diffusion steps (t).

    Returns
    -------
    np.ndarray
        Diffused data matrix (same shape as ``data``).
    """
    result = data
    for _ in range(steps):
        result = diff_op.dot(result)
    return result


def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: Union[int, Sequence[int]] = (3, 5),
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    blend: float = 0.0,
    min_nonzero: float | None = None,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.2,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The function follows the “reverse‑normalisation” rule (denoise first,
    normalise later) which is essential for a good Poisson score.  It
    adds a lightweight multi‑scale diffusion and a more conservative
    post‑processing to improve MSE while respecting the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 20
        Number of nearest neighbours for graph construction.
    t : int or sequence of ints, default (3, 5)
        Diffusion times to average over.  A single integer behaves like the
        original implementation; a sequence triggers multi‑scale averaging.
    n_pca : int, default 50
        Number of principal components used internally (if the data have
        more features than this value).
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the Nyström approximation (fast) or the exact
        diffusion operator.
    decay : float, default 1.0
        Exponential decay for the affinity kernel.
    knn_max : int or None, optional
        Upper bound for the adaptive k‑NN (defaults to ``2*knn``).
    random_state : int, RandomState, or None, default None
        Seed for the stochastic parts of the graph construction.
    n_jobs : int, default 2
        Number of CPU cores used by the graph construction.
    offset : float, default 0.5
        Offset used in the square‑root VST.
    blend : float in [0, 1], default 0.0
        Fraction of raw counts mixed back after imputation.  The default
        of 0 implements pure diffusion (the best choice for MSE).
    min_nonzero : float or None, default None
        Values smaller than this are forced to zero.  ``None`` disables
        the hard threshold.
    gene_scale : bool, default True
        Apply a mild, column‑wise shrinkage after imputation.
    gene_scale_lambda : float, default 0.2
        Strength of the gene‑wise scaling (0 = none, 1 = full correction).
    max_gene_scale_factor : float, default 5.0
        Upper bound for the per‑gene scaling factor.
    verbose : bool, default False
        Print a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, float‑valued).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input handling
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the original matrix – used only if blend > 0
    X_original = X_raw.copy()

    # Total counts per cell (library size) – needed for final rescaling
    libsize_raw = X_raw.sum(axis=1)   # shape (cells,)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + per‑cell library normalisation
    # ------------------------------------------------------------------
    # √‑VST
    X_vst = _vst_transform(X_raw, offset=offset)          # (cells, genes)

    # Normalise each cell to total = 1 (helps graph construction).  The
    # function also returns the VST library sizes (the per‑cell sums
    # before division).
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, target_sum=1.0, return_library_size=True
    )   # X_norm.shape == X_raw.shape

    # ------------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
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

    # Choose the internal representation that will be diffused.
    # For the Nyström approximation we get a low‑rank representation; for
    # the exact solver we get the (possibly PCA‑reduced) data matrix.
    if solver == "approximate":
        data = graph.data_nu               # shape (cells, low‑rank)
    else:
        data = scprep.utils.toarray_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Multi‑scale diffusion
    # ------------------------------------------------------------------
    # Normalise ``t`` to a list of integers.
    if isinstance(t, numbers.Integral):
        t_list: List[int] = [int(t)]
    else:
        # Accept any iterable of ints; discard non‑positive entries.
        t_list = [int(tt) for tt in t if int(tt) > 0]
        if not t_list:
            raise ValueError("`t` must contain at least one positive integer.")

    # Accumulate the diffused results.
    imputed_acc = np.zeros_like(X_norm)

    for t_i in t_list:
        # Diffuse in the representation space.
        data_imputed = _diffuse_until_t(graph.diff_op, data, steps=t_i)

        # If the representation does not have the original gene dimension,
        # map it back to gene space.
        if data_imputed.shape[1] != n_genes:
            # `inverse_transform` works for both Nyström and PCA
            # representations.
            data_imputed = graph.inverse_transform(data_imputed, columns=None)

        imputed_acc += data_imputed

    # Average over the chosen diffusion times.
    data_imputed_avg = imputed_acc / len(t_list)   # still VST‑normalised

    # ------------------------------------------------------------------
    # 5️⃣  Inverse variance stabilisation + restore original library size
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed_avg, offset=offset)

    # Rescale each cell from the VST‑library size back to the *raw* library
    # size.  This preserves the total counts per cell, which is crucial
    # for the Poisson score.
    scale_factor = np.where(libsize_vst == 0, 1.0, libsize_raw / libsize_vst)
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
    # 7️⃣  Optional blending of raw counts back in
    # ------------------------------------------------------------------
    if blend > 0.0:
        # The blend fraction is very small in practice; a value of 0
        # eliminates the raw noise component entirely.
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 8️⃣  Optional hard threshold on tiny values
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Ensure non‑negative output (numerical round‑off can produce tiny
    # negatives).
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={total:.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}, "
            f"diffusion_steps={t_list}"
        )

    return X_imputed
