"""
magic_denoise
==============

A lightweight, high‑performance implementation of the MAGIC imputation
algorithm with a few carefully‑chosen improvements:

* build the diffusion graph on the top highly‑variable genes only,
* avoid aggressive gene‑wise variance scaling (optional),
* use a variance‑stabilising square‑root transform with a tunable offset,
* blend a small fraction of the raw counts back into the output,
* enforce a hard zero‑threshold for sub‑single‑molecule values.

The function returns a dense ``np.ndarray`` of the same shape as the input
count matrix, ready to be evaluated with the supplied ``evaluate_mse`` and
``evaluate_poisson`` utilities.
"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools
import scanpy as sc
import scipy.sparse as sp
from typing import Tuple, Optional


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """
    Variance‑stabilising square‑root transform:

    ``y = sqrt(x + offset)``

    Parameters
    ----------
    counts : (n_cells, n_genes) float array
        Raw counts (or any non‑negative values).
    offset : float
        Small constant added before the square‑root.  ``0.5`` corresponds to the
        classic Anscombe transform.

    Returns
    -------
    transformed : np.ndarray, same shape as ``counts``
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """
    Inverse of the square‑root VST:

    ``x = max(y**2 - offset, 0)``

    The result is clipped at zero to avoid negative counts.

    Parameters
    ----------
    transformed : np.ndarray
        Output of :func:`_vst_transform`.
    offset : float
        Same offset used in the forward transform.

    Returns
    -------
    counts : np.ndarray
    """
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle column‑wise scaling that nudges the column sums of the imputed matrix
    towards the column sums of the original raw counts.

    ``shrink`` ∈ [0, 1] interpolates between “no scaling’’ (0) and “full
    correction’’ (1).  ``max_factor`` caps extreme changes.

    Parameters
    ----------
    original : np.ndarray (n_cells, n_genes)
        Raw counts.
    imputed : np.ndarray
        Denoised counts before scaling.
    shrink : float
        Weight of the correction term.
    max_factor : float
        Upper bound for the scaling factor.

    Returns
    -------
    scaled : np.ndarray
        Column‑scaled imputed matrix.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)
    # Avoid division by zero for genes that disappeared after diffusion
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)
    return imputed * factor


def _select_hvg(X: np.ndarray, n_hvg: Optional[int]) -> np.ndarray:
    """
    Very fast highly‑variable‑gene (HVG) selection based on gene variance.

    Parameters
    ----------
    X : np.ndarray (n_cells, n_genes)
        Pre‑processed (normally VST‑normalised) data.
    n_hvg : int or None
        Number of genes to keep.  If ``None`` or larger than the total number
        of genes, all genes are returned.

    Returns
    -------
    idx : np.ndarray of shape (n_selected,)
        Column indices of the selected HVGs.
    """
    n_genes = X.shape[1]
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes, dtype=np.int64)

    # Compute variance per gene (float32 → float64 for numerical safety)
    gene_var = np.var(X, axis=0, ddof=1)
    # Use ``argpartition`` for O(n) selection of the top‑n.
    # The result is unsorted – order does not matter for the graph.
    idx = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    return idx.astype(np.int64)


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    blend: float = 0.05,
    min_nonzero: float = 0.5,
    gene_scale: bool = False,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 3.0,
    n_hvg: int = 2000,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph construction & diffusion hyper‑parameters (see ``graphtools.Graph``).
    offset : float, default 0.5
        Offset for the variance‑stabilising square‑root transform.
    blend : float ∈ [0, 1], default 0.05
        Fraction of the original raw counts mixed back into the final result.
    min_nonzero : float, default 0.5
        After the final library‑size back‑scaling step, values below this
        threshold are forced to zero – this helps the Poisson loss.
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Optional mild gene‑wise shrinkage (disabled by default – can be
        enabled for very sparse data sets).
    n_hvg : int, default 2000
        Number of highly‑variable genes used for graph construction.  If the
        data set contains fewer genes, all genes are used.
    verbose : bool, default False
        If true, prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # ----------------------------------------------------------------------
    # 1️⃣  Input handling and sanity checks
    # ----------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float32)  # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Preserve a copy of the original matrix for blending / optional gene scaling
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)  # shape (n_cells,)

    # ----------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + library‑size normalisation
    # ----------------------------------------------------------------------
    # Square‑root transform (sqrt(x + offset))
    X_vst = _vst_transform(X_raw, offset)  # still raw scale

    # Normalise each cell to have total 1 (this is the “library size” for the
    # VST‑transformed data).  Scikit‑learn’s implementation is not needed – we
    # use scprep’s fast routine.
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # shape (cells, genes), rows sum to 1

    # ----------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection for graph construction
    # ----------------------------------------------------------------------
    hvg_idx = _select_hvg(X_norm, n_hvg)
    X_hvg = X_norm[:, hvg_idx]  # matrix used only for building the graph

    # Adjust ``n_pca`` if there are fewer HVGs than requested components.
    if n_pca is not None and X_hvg.shape[1] <= n_pca:
        n_pca_graph = None
    else:
        n_pca_graph = n_pca

    # ----------------------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC)
    # ----------------------------------------------------------------------
    graph = graphtools.Graph(
        X_hvg,
        n_pca=n_pca_graph,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
        solver=solver,
    )

    # ----------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised VST matrix using the graph operator
    # ----------------------------------------------------------------------
    # ``graph.diff_op`` is a row‑stochastic matrix (shape cells×cells).
    diff_op = graph.diff_op

    # Initialise the diffused matrix with the full normalised data.
    X_imputed_norm = X_norm.copy()

    for _ in range(t):
        # Sparse matrix @ dense matrix = dense; this is the core of MAGIC.
        X_imputed_norm = diff_op.dot(X_imputed_norm)

    # ----------------------------------------------------------------------
    # 6️⃣  Inverse VST → back to a count‑like space
    # ----------------------------------------------------------------------
    X_imputed_counts = _vst_inverse(X_imputed_norm, offset)

    # ----------------------------------------------------------------------
    # 7️⃣  Rescale each cell back to its original library size
    # ----------------------------------------------------------------------
    eps = 1e-12
    cell_sums = X_imputed_counts.sum(axis=1)  # totals after diffusion
    scale_factors = raw_libsize / (cell_sums + eps)  # shape (n_cells,)
    X_imputed_counts = X_imputed_counts * scale_factors[:, None]

    # ----------------------------------------------------------------------
    # 8️⃣  Optional mild gene‑wise shrinkage (prevents blow‑up of column sums)
    # ----------------------------------------------------------------------
    if gene_scale:
        X_imputed_counts = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed_counts,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ----------------------------------------------------------------------
    # 9️⃣  Blend a tiny fraction of the raw matrix (guards against over‑smoothing)
    # ----------------------------------------------------------------------
    if blend > 0.0:
        X_imputed_counts = (1.0 - blend) * X_imputed_counts + blend * X_original

    # ----------------------------------------------------------------------
    # 🔟  Hard threshold – force sub‑single‑molecule entries to zero
    # ----------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed_counts[X_imputed_counts < min_nonzero] = 0.0

    # Ensure non‑negative output (tiny negative values can appear due to floating‑point rounding)
    X_imputed_counts = np.clip(X_imputed_counts, 0.0, None)

    if verbose:
        total = X_imputed_counts.sum()
        min_val = X_imputed_counts.min()
        max_val = X_imputed_counts.max()
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={total:.2f}, min={min_val:.3f}, max={max_val:.3f}"
        )

    return X_imputed_counts
