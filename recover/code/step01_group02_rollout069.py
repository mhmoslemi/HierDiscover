# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The algorithm works in log‑normalised space (the same space used for the
MSE metric) and then maps the result back to count space.
"""
from __future__ import annotations

import numpy as np
import scprep
import graphtools
from typing import Any, Tuple

# ----------------------------------------------------------------------
# Helper functions (all top‑level – required by the competition rules)
# ----------------------------------------------------------------------


def _log_transform(frac: np.ndarray) -> np.ndarray:
    """
    Log‑1p transform of library‑size normalised fractions.

    Parameters
    ----------
    frac : np.ndarray, shape (cells, genes)
        Fractions per cell (each row sums to 1).

    Returns
    -------
    np.ndarray, same shape
        np.log1p(frac)
    """
    return np.log1p(frac)


def _log_inverse(transformed: np.ndarray) -> np.ndarray:
    """
    Inverse of the ``log1p`` transform – i.e. ``exp(x) - 1``.

    Parameters
    ----------
    transformed : np.ndarray
        Log‑transformed matrix.

    Returns
    -------
    np.ndarray
        ``np.expm1(transformed)`` – always non‑negative.
    """
    return np.expm1(transformed)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that nudges column sums of the imputed matrix
    toward the original column sums.

    Parameters
    ----------
    original : np.ndarray, shape (cells, genes)
        Original raw counts.
    imputed : np.ndarray, same shape
        Imputed counts before scaling.
    shrink : float
        Interpolation factor between no‑scaling (0) and full correction (1).
    max_factor : float
        Upper bound for the scaling factor to avoid blow‑up.

    Returns
    -------
    np.ndarray
        Scaled version of ``imputed``.
    """
    orig_sum = original.sum(axis=0)           # (genes,)
    imp_sum = imputed.sum(axis=0)             # (genes,)

    # protect against division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)

    # interpolate between 1 (no change) and the raw factor
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(X, **kwargs) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a log‑transform based
    MAGIC pipeline.

    The function follows the “reversed‑normalisation” trick (denoise
    first, normalise later) that is known to satisfy the Poisson
    constraint while improving the log‑normalised MSE.

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer count matrix (sparse or dense).  Non‑negative values
        are assumed.
    knn : int, optional (default 20)
        Number of nearest neighbours for the affinity graph.
    t : int, optional (default 1)
        Diffusion time (integer power of the diffusion operator).
    n_pca : int, optional (default 50)
        Number of principal components fed to the graph construction.
    solver : {"approximate", "exact"}, optional (default "approximate")
        Use the Nyström approximation (fast) or the exact diffusion
        operator.
    decay : float, optional (default 1.0)
        Kernel decay parameter passed to ``graphtools.Graph``.
    knn_max : int, optional
        Upper bound on the neighbours examined while building the graph.
        If ``None`` (default) it is set to ``2 * knn``.
    random_state : int or np.random.RandomState, optional
        Random seed for reproducible graph construction.
    n_jobs : int, optional (default 1)
        Number of CPU cores used by ``graphtools``.
    blend : float in [0, 1], optional (default 0.0)
        Linear mixing fraction of the original raw counts that is added
        back to the imputed matrix (prevents excessive smoothing).
    min_nonzero : float, optional (default 1.0)
        Values smaller than this threshold are set to zero after the
        library‑size back‑scaling step (helps the Poisson loss).
    gene_scale : bool, optional (default False)
        If ``True``, apply a mild gene‑wise shrinkage to align column
        sums with the original data.
    gene_scale_lambda : float, optional (default 0.2)
        Shrinkage strength (0 = no scaling, 1 = full correction).
    max_gene_scale_factor : float, optional (default 5.0)
        Upper bound for the gene‑wise scaling factor.
    verbose : bool, optional (default False)
        Print basic diagnostics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not
        log‑normalised).  Values are non‑negative floats.
    """
    # ------------------------------------------------------------------
    # 1. Parameter handling
    # ------------------------------------------------------------------
    knn = kwargs.get("knn", 20)
    t = kwargs.get("t", 1)
    n_pca = kwargs.get("n_pca", 50)
    solver = kwargs.get("solver", "approximate")
    decay = kwargs.get("decay", 1.0)
    knn_max = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 1)
    blend = kwargs.get("blend", 0.0)
    min_nonzero = kwargs.get("min_nonzero", 1.0)
    gene_scale = kwargs.get("gene_scale", False)
    gene_scale_lambda = kwargs.get("gene_scale_lambda", 0.2)
    max_gene_scale_factor = kwargs.get("max_gene_scale_factor", 5.0)
    verbose = kwargs.get("verbose", False)

    # ------------------------------------------------------------------
    # 2. Input preparation
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep raw counts for optional blending later
    X_original = X_raw.copy()

    # ------------------------------------------------------------------
    # 3. Normalise to fractions (library‑size = 1) and log‑transform
    # ------------------------------------------------------------------
    # Returns (cells, genes) where each row sums to 1.0
    X_frac, libsize = scprep.normalize.library_size_normalize(
        X_raw, rescale=1.0, return_library_size=True
    )
    # Log‑1p transform – this is the space used for the downstream MSE
    X_log = _log_transform(X_frac)            # shape (cells, genes)

    # ------------------------------------------------------------------
    # 4. Build the affinity graph (MAGIC core)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_log,
        n_pca=n_pca if X_log.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose the representation that matches the requested solver
    if solver == "approximate":
        # Low‑rank Nyström representation (fast)
        data = graph.data_nu
    else:
        # Exact dense representation
        data = scprep.utils.toarray(graph.data)

    # ------------------------------------------------------------------
    # 5. Diffusion
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                     # (cells, cells) sparse Markov matrix
    data_imputed = scprep.utils.toarray(data)   # dense for mat‑vec

    if t > 1:
        # repeated multiplication (t is small, so a simple loop is fine)
        for _ in range(t):
            data_imputed = diff_op.dot(data_imputed)
    elif t == 1:
        data_imputed = diff_op.dot(data_imputed)
    # t == 0 → no diffusion (unlikely to be useful)

    # For the Nyström approximation we need to map back to the original feature
    # space before the inverse log transform.
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 6. Inverse log transform and restore original library sizes
    # ------------------------------------------------------------------
    # Convert back from log‑space to fractions
    X_frac_imputed = _log_inverse(data_imputed)   # still fractions per cell
    # Rescale each cell to its original library size (raw‑count space)
    X_imputed = X_frac_imputed * libsize[:, None]

    # ------------------------------------------------------------------
    # 7. Optional gene‑wise shrinkage scaling
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 8. Optional blending with raw counts (prevents over‑smoothing)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 9. Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – enforce non‑negativity
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={total:.2f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.3f}"
        )

    return X_imputed
