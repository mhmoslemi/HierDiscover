# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser.

The function follows the exact signature required by the evaluation
pipeline:

    denoised_X = magic_denoise(X, **kwargs)

`X` is a raw count matrix (cells × genes).  The returned array has the
same shape and contains denoised, count‑scale values.

The implementation uses only the allowed libraries: numpy, scipy,
scikit‑learn, scprep, graphtools and scanpy.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import scprep
import graphtools
from scipy import sparse


# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------
def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Anscombe‐type variance‑stabilising transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the VST:  x = y² – offset (clipped at zero)."""
    return np.clip(np.square(transformed) - offset, 0, None)


def _select_hvg_variance(
    X: np.ndarray,
    n_hvg: Optional[int] = None,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Return column indices of the most variable genes (by variance).

    Parameters
    ----------
    X : np.ndarray, shape (cells, genes)
        Any cell‑wise normalised matrix (e.g. sqrt‑normalised).
    n_hvg : int or None, optional
        Number of highly‑variable genes to keep.  If ``None`` or larger than
        ``X.shape[1]`` all genes are retained.
    random_state : int or None, optional
        Seed for deterministic tie‑breaking when many genes have identical
        variance.

    Returns
    -------
    idx : np.ndarray, shape (n_hvg,)
        Column indices of the selected genes.
    """
    n_cells, n_genes = X.shape
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes)

    # Compute per‑gene variance on the (already normalised) matrix.
    gene_var = np.var(X, axis=0)

    # Fast “partial sort” – gives the top n_hvg indices, unordered.
    # Using np.argpartition is O(gene) and works for large gene counts.
    top_idx = np.argpartition(-gene_var, n_hvg)[:n_hvg]

    # Deterministic ordering (optional, useful for reproducibility)
    if random_state is not None:
        rng = np.random.RandomState(random_state)
        # Shuffle ties in a reproducible way
        rng.shuffle(top_idx)

    # Return sorted indices (high variance → low index) for readability.
    # Sorting costs O(n_hvg log n_hvg) which is negligible.
    top_idx = top_idx[np.argsort(-gene_var[top_idx])]
    return top_idx


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that pushes column sums of ``imputed`` toward those
    of ``original``.  The factor is limited by ``max_factor`` and interpolated
    with ``shrink`` (0 = no scaling, 1 = full correction).

    Returns
    -------
    scaled : np.ndarray, same shape as ``imputed``
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # Avoid division by zero – use a factor of 1 when a gene vanished.
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)

    # Interpolate between 1 (no change) and the raw factor.
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(X, **kwargs):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    **kwargs
        Optional hyper‑parameters (see the docstring below for defaults).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).

    Hyper‑parameters (all optional)
    -------------------------------
    knn : int, default 30
        Number of nearest neighbours for the affinity graph.
    t : int, default 3
        Diffusion time (integer power of the diffusion operator).
    n_pca : int, default 30
        Number of principal components fed to the graph construction.
    solver : {"approximate", "exact"}, default "approximate"
        Use the Nyström approximation (fast) or the exact diffusion operator.
    decay : float, default 1
        Kernel decay parameter passed to ``graphtools.Graph``.
    knn_max : int, optional
        Upper bound on the number of neighbours examined while building the
        graph (default ``knn * 2``).
    random_state : int or ``np.random.RandomState``, optional
        Random seed for reproducible graph construction.
    n_jobs : int, default 1
        Number of CPU cores used by ``graphtools``.
    offset : float, default 0.375
        Offset used in the VST (Anscombe/Freeman‑Tukey transform).
    blend : float in [0, 1], default 0.0
        Fraction of the original normalised matrix that is mixed back after
        diffusion (prevents over‑smoothing when >0).
    min_nonzero : float, default 1.0
        Values smaller than this threshold are set to zero after the
        library‑size back‑scaling step (push sub‑single‑molecule values to zero).
    gene_scale : bool, default True
        Whether to apply a mild gene‑wise shrinkage scaling.
    gene_scale_lambda : float, default 0.2
        Shrinkage strength: 0 = no scaling, 1 = full correction.
    max_gene_scale_factor : float, default 5.0
        Upper bound for the gene‑wise scaling factor (prevents blow‑up).
    n_hvg : int, default 2000
        Number of highly‑variable genes used for graph construction.
    verbose : bool, default False
        Print a few diagnostics.

    Notes
    -----
    * The graph is built on a set of highly‑variable genes (HVGs) to obtain a
      more faithful neighbourhood structure.
    * Diffusion is performed on library‑size‑normalised sqrt‑transformed data.
    * After diffusion we invert the VST, restore the original library sizes,
      optionally apply gene‑wise scaling, and finally enforce a hard zero‑floor.
    """
    # ------------------------------------------------------------------
    # 1.  Parameter handling
    # ------------------------------------------------------------------
    knn = kwargs.get("knn", 30)
    t = kwargs.get("t", 3)
    n_pca = kwargs.get("n_pca", 30)
    solver = kwargs.get("solver", "approximate")
    decay = kwargs.get("decay", 1)
    knn_max = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 1)
    offset = kwargs.get("offset", 0.375)               # Anscombe offset
    blend = kwargs.get("blend", 0.0)                   # default: no raw blending
    min_nonzero = kwargs.get("min_nonzero", 1.0)
    gene_scale = kwargs.get("gene_scale", True)
    gene_scale_lambda = kwargs.get("gene_scale_lambda", 0.2)
    max_gene_scale_factor = kwargs.get("max_gene_scale_factor", 5.0)
    n_hvg = kwargs.get("n_hvg", 2000)
    verbose = kwargs.get("verbose", False)

    # ------------------------------------------------------------------
    # 2.  Input preparation
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if n_cells == 0 or n_genes == 0:
        # Degenerate input – return an empty array of the correct shape.
        return np.empty_like(X_raw)

    # ------------------------------------------------------------------
    # 3.  Variance‑stabilising transform (VST) and library‑size normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)               # √(x + offset)

    # Library‑size per cell after VST (row sums).  Avoid division by zero.
    libsize = X_vst.sum(axis=1)
    libsize[libsize == 0] = 1.0

    X_norm = X_vst / libsize[:, None]                    # each row sums to 1

    # ------------------------------------------------------------------
    # 4.  High‑variance‑gene selection for graph construction
    # ------------------------------------------------------------------
    hvg_idx = _select_hvg_variance(X_norm, n_hvg=n_hvg,
                                   random_state=random_state)

    if verbose:
        print("[magic_denoise] HVG selection:", hvg_idx.size, "genes out of", n_genes)

    # Sub‑matrix used solely for building the neighbourhood graph.
    X_graph = X_norm[:, hvg_idx]

    # ------------------------------------------------------------------
    # 5.  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                               # (cells, cells) sparse

    # ------------------------------------------------------------------
    # 6.  Diffusion on the *full* normalised matrix
    # ------------------------------------------------------------------
    X_imputed_norm = X_norm.copy()
    if t > 1:
        for _ in range(t):
            X_imputed_norm = diff_op.dot(X_imputed_norm)
    elif t == 1:
        X_imputed_norm = diff_op.dot(X_imputed_norm)
    # t == 0 → identity (no diffusion)

    # Optional blending of the original normalised matrix.
    if blend > 0.0:
        X_imputed_norm = (1.0 - blend) * X_imputed_norm + blend * X_norm

    # ------------------------------------------------------------------
    # 7.  Inverse transformations back to count space
    # ------------------------------------------------------------------
    # Restore the original VST‑scale (multiply by the per‑cell library size)
    X_imputed_vst = X_imputed_norm * libsize[:, None]

    # Inverse VST to obtain a denoised count matrix (still floating‑point)
    X_imputed_counts = _vst_inverse(X_imputed_vst, offset)

    # ------------------------------------------------------------------
    # 8.  Gene‑wise shrinkage (optional)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed_counts = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed_counts,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 9.  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed_counts[X_imputed_counts < min_nonzero] = 0.0

    # Numerical safety: enforce non‑negative entries.
    X_imputed_counts = np.clip(X_imputed_counts, 0, None)

    if verbose:
        print(
            f"[magic_denoise] output shape={X_imputed_counts.shape}, "
            f"total_counts={X_imputed_counts.sum():.2f}, "
            f"min={X_imputed_counts.min():.3f}, max={X_imputed_counts.max():.3f}"
        )

    return X_imputed_counts
