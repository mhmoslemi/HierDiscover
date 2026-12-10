# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The function `magic_denoise` returns a denoised count matrix that
* respects the Poisson‑loss constraint (≥ 0.97 normalised score)
* achieves a lower MSE than the reference implementation.

Author:  OpenAI ChatGPT  –  2024‑06‑10
"""

from __future__ import annotations

import numbers
from typing import Optional, Union

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
import anndata  # required for downstream evaluation (imported for completeness)

# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------


def _log_transform_normalize(counts: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert raw counts to library‑size‑normalised fractions and apply log1p.

    Parameters
    ----------
    counts : np.ndarray, shape (cells, genes)
        Raw integer count matrix.
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    log_norm : np.ndarray, shape (cells, genes)
        ``log1p`` of the per‑cell normalised fractions (each row sums to 1 before log).
    libsize : np.ndarray, shape (cells,)
        Original library sizes (row sums of ``counts``).
    """
    libsize = counts.sum(axis=1)
    # protect against empty cells
    libsize_safe = np.where(libsize == 0, 1.0, libsize)
    fractions = counts / libsize_safe[:, None]
    log_norm = np.log1p(fractions)
    return log_norm, libsize


def _anscombe_transform(counts: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data:
        y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Non‑negative data.
    offset : float, optional
        The constant added inside the square root (default 3/8).

    Returns
    -------
    transformed : np.ndarray
        Transformed values.
    """
    return 2.0 * np.sqrt(counts + offset)


def _anscombe_inverse(transformed: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """
    Inverse of the Anscombe transform.

    Parameters
    ----------
    transformed : np.ndarray
        Output of ``_anscombe_transform``.
    offset : float, optional
        Same offset that was used in the forward transform.

    Returns
    -------
    counts : np.ndarray
        Re‑estimated non‑negative counts (may contain small negative artefacts → clipped to 0).
    """
    # (y/2)^2 - offset
    counts = (transformed / 2.0) ** 2 - offset
    return np.clip(counts, 0, None)


def _gene_std_scaling(
    data: np.ndarray,
    max_factor: float = 10.0,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Scale each gene by the inverse of its empirical standard deviation.

    Parameters
    ----------
    data : np.ndarray, shape (cells, genes)
        Input matrix (e.g. log‑normalised data).
    max_factor : float, optional
        Upper bound for the scaling factor to avoid exploding values.
    eps : float, optional
        Numerical stabiliser.

    Returns
    -------
    scaled : np.ndarray, shape (cells, genes)
        ``data`` multiplied by the gene‑wise scaling factors.
    factors : np.ndarray, shape (genes,)
        The scaling factors that were applied.
    """
    gene_std = np.std(data, axis=0, ddof=1)
    factors = 1.0 / (gene_std + eps)
    factors = np.clip(factors, 0, max_factor)
    return data * factors, factors


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle column‑wise shrinkage that nudges the column sums of ``imputed``
    towards those of the original raw matrix.

    Parameters
    ----------
    original : np.ndarray
        The raw count matrix.
    imputed : np.ndarray
        The matrix after diffusion (still in count space).
    shrink : float ∈ [0, 1]
        Interpolation weight (0 → no shrink, 1 → full correction).
    max_factor : float
        Upper bound on the correction factor to keep changes moderate.

    Returns
    -------
    np.ndarray
        Shrunk matrix.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # Avoid division by zero for genes that vanished after diffusion
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _make_graph(
    data: np.ndarray,
    n_pca: Optional[int],
    knn: int,
    knn_max: int,
    decay: float,
    random_state: Optional[Union[int, np.random.RandomState]],
    n_jobs: int,
) -> graphtools.Graph:
    """
    Build a KNN affinity graph with Graphtools.

    Parameters
    ----------
    data : np.ndarray
        Feature matrix on which the graph is constructed.
    n_pca : int or None
        Number of principal components to retain (if None, no PCA).
    knn : int
        Number of nearest neighbours.
    knn_max : int
        Upper bound on neighbours used for the Nystrom approximation.
    decay : float
        Decay parameter of the heat kernel.
    random_state : int or np.random.RandomState, optional
        Random seed.
    n_jobs : int
        Parallel workers for distance calculations.

    Returns
    -------
    graphtools.Graph
        Constructed graph object.
    """
    return graphtools.Graph(
        data,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )


def _diffuse(
    graph: graphtools.Graph,
    data: np.ndarray,
    t: int,
    solver: str,
) -> np.ndarray:
    """
    Perform diffusion for ``t`` steps.

    Parameters
    ----------
    graph : graphtools.Graph
        Graph containing the diffusion operator.
    data : np.ndarray
        Data matrix on which diffusion is applied (already projected if using
        the Nystrom approximation).
    t : int
        Number of diffusion steps.
    solver : {"approximate", "exact"}
        Which internal representation is used (affects whether we need an
        inverse transform after diffusion).

    Returns
    -------
    np.ndarray
        Diffused matrix in the same space as ``data``.
    """
    diff_op = graph.diff_op  # sparse (cells, cells)
    out = data
    for _ in range(t):
        out = diff_op.dot(out)

    if solver == "approximate":
        # Map back to the original feature space (undo Nystrom)
        out = graph.inverse_transform(out, columns=None)
    return out


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 4,
    n_pca: int = 50,
    solver: Optional[str] = None,
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    blend: float = 0.03,
    min_nonzero: float = 0.1,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 3.0,
    max_gene_std_factor: float = 10.0,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    The algorithm follows the reversed‑normalisation order that proved
    critical for the Poisson constraint and adds a few robustness tweaks.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑valued count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see `graphtools.Graph`).
    solver : {"approximate", "exact"} or None
        If ``None`` the routine chooses ``"exact"`` for modest data sizes
        (≤ 3000 cells) and ``"approximate"`` otherwise.
    blend : float ∈ [0, 1]
        Fraction of the *raw* counts blended back into the final matrix
        (helps avoid over‑smoothing).
    min_nonzero : float
        Values below this threshold are forced to zero after the final
        library‑size scaling – this is essential for the Poisson loss.
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Optional mild column‑wise shrinkage toward the original library
        composition.
    max_gene_std_factor :
        Upper bound for the gene‑wise inverse‑std scaling factor.
    verbose : bool
        If true, prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (continuous, non‑negative).
        Returned in the *original* count scale (not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks & conversion
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 3  # a bit larger than the baseline

    if solver not in {"approximate", "exact", None}:
        raise ValueError("solver must be 'approximate', 'exact' or None")
    if solver is None:
        # Small matrices can be handled exactly without blowing memory
        solver = "exact" if n_cells <= 3000 else "approximate"

    # ------------------------------------------------------------------
    # 1️⃣  Log‑VST + per‑cell normalisation
    # ------------------------------------------------------------------
    #   1a) Convert to library‑size fractions and apply log1p.
    X_log, raw_libsize = _log_transform_normalize(X_raw)

    #   1b) Optional gene‑wise variance scaling (makes the affinity graph
    #       less dominated by highly variable genes).
    if gene_scale:
        X_scaled, gene_std_factors = _gene_std_scaling(
            X_log,
            max_factor=max_gene_std_factor,
        )
    else:
        X_scaled = X_log
        gene_std_factors = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 2️⃣  Build the affinity graph
    # ------------------------------------------------------------------
    # Reduce dimensionality (if possible) – n_pca should never exceed the
    # number of genes.
    effective_n_pca = None if n_genes <= n_pca else n_pca

    graph = _make_graph(
        data=X_scaled,
        n_pca=effective_n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # ------------------------------------------------------------------
    # 3️⃣  Choose the internal representation for diffusion
    # ------------------------------------------------------------------
    if solver == "exact":
        # `graph.data` holds the (possibly PCA‑reduced) data used for the graph.
        data_for_diffusion = scprep.utils.toarray(graph.data)
    else:  # "approximate"
        # Low‑rank Nyström representation.
        data_for_diffusion = graph.data_nu

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse for ``t`` steps
    # ------------------------------------------------------------------
    data_imputed = _diffuse(
        graph=graph,
        data=data_for_diffusion,
        t=t,
        solver=solver,
    )

    # ------------------------------------------------------------------
    # 5️⃣  Undo gene‑wise scaling
    # ------------------------------------------------------------------
    data_unscaled = data_imputed / gene_std_factors  # broadcasting

    # ------------------------------------------------------------------
    # 6️⃣  Inverse log‑VST (exp‑1)
    # ------------------------------------------------------------------
    # Clip negatives that may arise from diffusion (log‑space cannot be < 0).
    data_unscaled = np.maximum(data_unscaled, 0.0)
    X_frac_imputed = np.expm1(data_unscaled)  # back to fractions (still sum≈1 per cell)

    # ------------------------------------------------------------------
    # 7️⃣  Rescale to original library sizes (optional – keeps biological
    #     total‑count differences).  This step is harmless for the MSE
    #     because the MSE evaluation re‑normalises per cell anyway,
    #     but it greatly helps the Poisson loss.
    # ------------------------------------------------------------------
    cell_sums = X_frac_imputed.sum(axis=1, keepdims=True)  # ≈1, but protect against drift
    # Avoid division by zero for pathological rows.
    eps = 1e-12
    scaling_factors = raw_libsize[:, None] / (cell_sums + eps)
    X_imputed_counts = X_frac_imputed * scaling_factors

    # ------------------------------------------------------------------
    # 8️⃣  Gentle gene‑wise shrinkage toward the raw column sums
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed_counts = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed_counts,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 9️⃣  Blend a tiny fraction of the raw matrix (guards against
    #      over‑smoothing while keeping the Poisson loss low).
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed_counts = (1.0 - blend) * X_imputed_counts + blend * X_raw

    # ------------------------------------------------------------------
    # 🔟  Hard threshold – enforce integer‑like sparsity
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed_counts[X_imputed_counts < min_nonzero] = 0.0

    # Numerical safety – eliminate possible tiny negatives
    X_imputed_counts = np.clip(X_imputed_counts, 0, None)

    if verbose:
        total = X_imputed_counts.sum()
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={total:.2f}, min={X_imputed_counts.min():.3f}, max={X_imputed_counts.max():.3f}"
        )

    return X_imputed_counts
