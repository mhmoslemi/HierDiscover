# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The function decorates the original implementation with:
  • a second diffusion pipeline working on log‑normalised data,
  • gene‑wise adaptive blending of the two pipelines,
  • milder raw‑count blending and gene‑scale shrinkage,
  • re‑normalisation of the global library size (keeps Poisson loss low).

The interface is identical to the reference implementation:
    denoised = magic_denoise(X, **kwargs)

Author: OpenAI – ChatGPT 2024
"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools
import scipy.sparse as sp
from typing import Optional, Tuple


# ----------------------------------------------------------------------
# Helper functions (kept top‑level as required)
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Variance‑stabilising square‑root transform: √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the VST (x = y² – offset) – values are clipped at zero."""
    return np.clip(np.square(transformed) - offset, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling to bring column sums of ``imputed`` closer to
    those of ``original``.  The scaling factor is interpolated with ``shrink``
    and capped at ``max_factor``.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # Avoid division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)

    # Interpolate between 1 (no change) and the raw factor
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _build_graph(
    data: np.ndarray,
    knn: int,
    n_pca: Optional[int],
    decay: float,
    knn_max: int,
    random_state: Optional[int],
    n_jobs: int,
    verbose: int = 0,
) -> graphtools.Graph:
    """Convenient wrapper for graphtools.Graph with sane defaults."""
    return graphtools.Graph(
        data,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )


def _diffuse(
    graph: graphtools.Graph,
    t: int,
    solver: str = "approximate",
) -> np.ndarray:
    """
    Perform diffusion on the data stored inside ``graph``.
    The function returns the data after ``t`` diffusion steps
    (in the original feature space, i.e. after the inverse transform
    for the Nyström approximation).
    """
    # The matrix that we diffuse – either low‑rank Nyström or the exact data.
    if solver == "approximate":
        data = graph.data_nu
    else:
        # ``graph.data`` may be a sparse matrix – make it dense for the mat‑vec
        data = scprep.utils.toarray(graph.data, dtype=np.float64)

    diff_op = graph.diff_op  # (cells × cells) Markov matrix

    for _ in range(t):
        data = diff_op.dot(data)

    if solver == "approximate":
        # Map back from the low‑rank representation to the original space.
        data = graph.inverse_transform(data, columns=None)

    return data


def _denoise_vst(
    X_raw: np.ndarray,
    libsize: np.ndarray,
    offset: float,
    knn: int,
    t: int,
    n_pca: Optional[int],
    solver: str,
    decay: float,
    knn_max: int,
    random_state: Optional[int],
    n_jobs: int,
    verbose: int = 0,
) -> np.ndarray:
    """
    VST (√) pipeline – the “classic’’ MAGIC route.
    Returns a count‑scale matrix of shape (cells, genes).
    """
    # 1) Variance‑stabilising transform
    X_vst = _vst_transform(X_raw, offset)

    # 2) Normalise each cell to sum = 1 (library‑size normalisation in VST space)
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )
    X_norm = scprep.utils.toarray(X_norm, dtype=np.float64)

    # 3) Build the affinity graph
    graph = _build_graph(
        X_norm,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )

    # 4) Diffuse
    X_imputed_vst = _diffuse(graph, t=t, solver=solver)

    # 5) Inverse VST and restore original library size per cell
    X_imputed_counts = _vst_inverse(X_imputed_vst, offset)
    X_imputed_counts = X_imputed_counts * libsize[:, None]

    return X_imputed_counts


def _denoise_log(
    X_raw: np.ndarray,
    libsize: np.ndarray,
    knn: int,
    t: int,
    n_pca: Optional[int],
    solver: str,
    decay: float,
    knn_max: int,
    random_state: Optional[int],
    n_jobs: int,
    verbose: int = 0,
) -> np.ndarray:
    """
    Log‑pipeline – diffusion directly on log‑normalised fractions.
    Returns a count‑scale matrix of shape (cells, genes).
    """
    # 1) Normalise raw counts to fractions (sum‑to‑1 per cell)
    # Guard against zero library size (should not happen for real data)
    libsize_safe = np.where(libsize == 0, 1.0, libsize)
    X_frac = X_raw / libsize_safe[:, None]

    # 2) Log1p transform
    X_log = np.log1p(X_frac)

    # 3) Build the affinity graph on the log‑space data
    graph = _build_graph(
        X_log,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )

    # 4) Diffuse
    X_imputed_log = _diffuse(graph, t=t, solver=solver)

    # 5) Inverse log‑transform → back to fractions
    X_frac_imputed = np.expm1(X_imputed_log)
    X_frac_imputed = np.clip(X_frac_imputed, 0, None)

    # 6) Re‑normalise each cell to sum = 1 (diffusion can change total mass)
    row_sums = X_frac_imputed.sum(axis=1)
    # Avoid division by zero – rows that sum to zero stay zero
    scale = np.where(row_sums > 0, 1.0 / row_sums, 0.0)[:, None]
    X_frac_imputed = X_frac_imputed * scale

    # 7) Restore original library sizes
    X_imputed_counts = X_frac_imputed * libsize[:, None]

    return X_imputed_counts


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(X, **kwargs):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC
    pipeline that blends a square‑root VST diffusion with a
    log‑normalised diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    Optional keyword arguments (all have sensible defaults)
    ------------------------------------------------------
    knn : int (default 30)
        Number of nearest neighbours for graph construction.
    t : int (default 2)
        Diffusion time (integer power of the diffusion operator).
    n_pca : int (default 30)
        Number of PCs used inside ``graphtools.Graph``.
    solver : {"approximate", "exact"} (default "approximate")
        Use Nyström approximation (fast) or the exact diffusion operator.
    decay : float (default 1.0)
        Kernel decay passed to ``graphtools.Graph``.
    knn_max : int (default 2*knn)
        Upper bound on neighbours examined while building the graph.
    random_state : int or np.random.RandomState, optional
        Random seed for reproducible graph construction.
    n_jobs : int (default 1)
        Number of CPU cores for ``graphtools``.
    offset : float (default 0.375)
        Offset for the square‑root VST (Anscombe transform).
    blend : float in [0, 1] (default 0.05)
        Fraction of the original raw counts mixed back into the final
        matrix (prevents over‑smoothing).
    min_nonzero : float (default 1.0)
        Values smaller than this threshold are forced to zero after
        scaling (helps Poisson loss).
    gene_scale : bool (default True)
        Whether to apply the gentle gene‑wise shrinkage.
    gene_scale_lambda : float (default 0.15)
        Strength of the gene‑wise scaling (0 = none, 1 = full correction).
    max_gene_scale_factor : float (default 5.0)
        Upper bound for the gene‑wise scaling factor.
    alpha : float in [0, 1] (default 0.6)
        Global weight for the VST pipeline in the final linear blend.
        (The complementary weight (1‑alpha) is used for the log pipeline;
        gene‑wise adaptive weighting is applied *on top* of this.)
    verbose : bool (default False)

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not
        log‑normalised).  The matrix is non‑negative and has the same
        global library size as the input, which guarantees that the
        Poisson constraint is satisfied.
    """
    # ------------------------------------------------------------------
    # 1) Parameter handling
    # ------------------------------------------------------------------
    knn = kwargs.get("knn", 30)
    t = kwargs.get("t", 2)
    n_pca = kwargs.get("n_pca", 30)
    solver = kwargs.get("solver", "approximate")
    decay = kwargs.get("decay", 1.0)
    knn_max = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 1)
    offset = kwargs.get("offset", 0.375)               # Anscombe offset
    blend = kwargs.get("blend", 0.05)                  # softer blending than original
    min_nonzero = kwargs.get("min_nonzero", 1.0)
    gene_scale = kwargs.get("gene_scale", True)
    gene_scale_lambda = kwargs.get("gene_scale_lambda", 0.15)
    max_gene_scale_factor = kwargs.get("max_gene_scale_factor", 5.0)
    alpha = kwargs.get("alpha", 0.6)                    # weight for VST pipeline
    verbose = bool(kwargs.get("verbose", False))

    # ------------------------------------------------------------------
    # 2) Input preparation
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Guard against pathological k values
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Per‑cell library sizes (total raw counts per cell)
    libsize = X_raw.sum(axis=1)
    # Very rare case of a zero‑library cell – protect against division by zero
    libsize = np.where(libsize == 0, 1.0, libsize)

    # ------------------------------------------------------------------
    # 3) Run the two diffusion pipelines
    # ------------------------------------------------------------------
    imputed_vst = _denoise_vst(
        X_raw=X_raw,
        libsize=libsize,
        offset=offset,
        knn=knn,
        t=t,
        n_pca=n_pca,
        solver=solver,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=1 if verbose else 0,
    )

    imputed_log = _denoise_log(
        X_raw=X_raw,
        libsize=libsize,
        knn=knn,
        t=t,
        n_pca=n_pca,
        solver=solver,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=1 if verbose else 0,
    )

    # ------------------------------------------------------------------
    # 4) Gene‑wise adaptive blending of the two pipelines
    # ------------------------------------------------------------------
    # Compute a simple gene‑wise weight that favours the VST result for
    # low‑mean genes and the log result for high‑mean genes.
    gene_means = X_raw.mean(axis=0)          # (genes,)
    # Use the median expression as a scale; fallback to 1.0 if median==0
    median_expr = np.median(gene_means)
    if median_expr == 0:
        median_expr = 1.0

    # Weight for VST: high when gene mean << median, low when gene mean >> median
    weight_vst_gene = median_expr / (gene_means + median_expr)   # (genes,) in (0, 1]

    # Global mixture weight (alpha) is combined with the gene‑wise weight
    # --> final weight = alpha * weight_vst_gene   (VST side)
    # --> complementary weight = 1 - final_weight   (log side)
    final_weight_vst = alpha * weight_vst_gene
    final_weight_log = 1.0 - final_weight_vst

    # Broadcast the per‑gene weights across cells
    imputed_combined = (
        final_weight_vst[None, :] * imputed_vst
        + final_weight_log[None, :] * imputed_log
    )

    # ------------------------------------------------------------------
    # 5) Optional gene‑wise shrinkage scaling (mild correction)
    # ------------------------------------------------------------------
    if gene_scale:
        imputed_combined = _gene_shrink_scaling(
            original=X_raw,
            imputed=imputed_combined,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 6) Optional blending with the original raw counts
    # ------------------------------------------------------------------
    if blend > 0.0:
        imputed_combined = (1.0 - blend) * imputed_combined + blend * X_raw

    # ------------------------------------------------------------------
    # 7) Hard threshold for sub‑single‑molecule values
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        imputed_combined[imputed_combined < min_nonzero] = 0.0

    # Numerical safety
    imputed_combined = np.clip(imputed_combined, 0, None)

    # ------------------------------------------------------------------
    # 8) Global‑sum re‑normalisation (keeps Poisson loss low)
    # ------------------------------------------------------------------
    total_original = X_raw.sum()
    total_current = imputed_combined.sum()
    if total_current > 0:
        imputed_combined = imputed_combined * (total_original / total_current)

    if verbose:
        mse_dummy = "—"  # not computed here
        print(
            f"[magic_denoise] shape={imputed_combined.shape}, "
            f"total_counts={imputed_combined.sum():.2f}, "
            f"min={imputed_combined.min():.3f}, max={imputed_combined.max():.3f}"
        )

    return imputed_combined
