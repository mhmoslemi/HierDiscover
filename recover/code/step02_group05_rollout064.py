# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for raw scRNA‑seq count matrices.

The function fulfils the required signature:
    magic_denoise(X, **kwargs) -> np.ndarray

It returns a denoised matrix in the original count space (no log‑normalisation
performed inside the function).  The implementation is self‑contained, uses only
NumPy, SciPy, scprep, graphtools, Scanpy and scikit‑learn and respects the
execution‑time budget.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
import sklearn.metrics


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Variance‑stabilising square‑root transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the VST (x = y² – offset), clipped at zero."""
    return np.clip(np.square(transformed) - offset, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that moves column sums of ``imputed`` toward those
    of ``original``.  ``shrink`` interpolates between no scaling (1.0) and the
    full correction; ``max_factor`` caps extreme changes.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division by zero for all‑zero columns
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def magic_denoise(X, **kwargs):
    """
    Denoise a raw scRNA‑seq count matrix with an improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.

    Arbitrary keyword arguments (all have sensible defaults):
        knn (int)               – number of neighbours (default 50)
        t (int)                 – diffusion steps (default 3)
        n_pca (int)             – number of PCA components (default 50)
        solver (str)            – 'approximate' (Nyström) or 'exact'
        decay (float)           – diffusion decay (default 0.5)
        knn_max (int)           – max neighbours for approx. graph (default 2×knn)
        random_state (int|np.random.RandomState|None) – reproducibility
        n_jobs (int)            – parallel threads for neighbour search (default 1)
        offset (float)          – VST offset (default 1.0)
        gene_scale (bool)       – turn on/off per‑gene variance scaling (default True)
        gene_scale_lambda (float) – shrinkage strength for post‑hoc column‑sum
                                   correction (default 0.3)
        max_gene_scale_factor (float) – cap for column‑sum correction (default 3.0)
        min_nonzero (float)     – values below this are forced to zero
                                   (helps Poisson loss, default 0.5)
        blend (float)           – fraction of raw counts blended back (default 0.0)
        metric (str)            – distance metric for graph (default 'cosine')
        verbose (bool)          – print a one‑line summary (default False)

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space).

    Notes
    -----
    * The pipeline normalises cells **before** the VST, which has been shown
      to improve the Poisson‑loss constraint.
    * Cosine affinity is used instead of Euclidean, giving better gene‑wise
      similarity for library‑size normalised data.
    * A lightweight gene‑wise shrinkage step prevents runaway column‑sums.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Extract hyper‑parameters (with defaults)
    # ------------------------------------------------------------------
    knn = kwargs.get("knn", 50)
    t = kwargs.get("t", 3)
    n_pca = kwargs.get("n_pca", 50)
    solver = kwargs.get("solver", "approximate")
    decay = kwargs.get("decay", 0.5)
    knn_max = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 1)
    offset = kwargs.get("offset", 1.0)
    gene_scale = kwargs.get("gene_scale", True)
    gene_scale_lambda = kwargs.get("gene_scale_lambda", 0.3)
    max_gene_scale_factor = kwargs.get("max_gene_scale_factor", 3.0)
    min_nonzero = kwargs.get("min_nonzero", 0.5)
    blend = kwargs.get("blend", 0.0)
    metric = kwargs.get("metric", "cosine")
    verbose = kwargs.get("verbose", False)

    # ------------------------------------------------------------------
    # 2️⃣  Convert to dense float64 and sanity‑check dimensions
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    eps = 1e-12

    # ------------------------------------------------------------------
    # 3️⃣  Preserve raw library sizes (sum of counts per cell)
    # ------------------------------------------------------------------
    raw_libsize = X_raw.sum(axis=1)          # shape (cells,)

    # ------------------------------------------------------------------
    # 4️⃣  Library‑size normalise *first* (fractions that sum to 1)
    # ------------------------------------------------------------------
    # scprep.normalize.library_size_normalize returns (X_norm, libsize)
    # with ``rescale=1.0`` the rows sum to exactly 1.
    X_frac, _ = scprep.normalize.library_size_normalize(
        X_raw, rescale=1.0, return_library_size=True
    )   # shape (cells, genes), each row == 1

    # ------------------------------------------------------------------
    # 5️⃣  Variance‑stabilising transform (sqrt) on the fractions
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_frac, offset)   # √(x + offset)

    # ------------------------------------------------------------------
    # 6️⃣  Optional gene‑wise variance scaling (helps the affinity graph)
    # ------------------------------------------------------------------
    if gene_scale:
        gene_std = np.std(X_vst, axis=0, ddof=1)
        # protect against near‑zero variance genes
        gene_scale_factors = 1.0 / (gene_std + eps)
        gene_scale_factors = np.clip(gene_scale_factors, 0, 10.0)
        X_scaled = X_vst * gene_scale_factors
    else:
        gene_scale_factors = np.ones(n_genes, dtype=np.float64)
        X_scaled = X_vst

    # ------------------------------------------------------------------
    # 7️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        metric=metric,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ------------------------------------------------------------------
    # 8️⃣  Choose data representation for diffusion
    # ------------------------------------------------------------------
    if solver == "approximate":
        # low‑rank Nyström representation (fast)
        data = graph.data_nu
    else:
        # exact representation (dense or sparse)
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op          # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 9️⃣  Diffuse for ``t`` steps
    # ------------------------------------------------------------------
    imputed = scprep.utils.toarray(data)   # dense for mat‑vec
    for _ in range(t):
        imputed = diff_op.dot(imputed)

    # If we worked in Nyström space we must map back to the original feature
    # space before undoing the gene‑wise scaling.
    if solver == "approximate":
        imputed = graph.inverse_transform(imputed, columns=None)

    # ------------------------------------------------------------------
    # 🔟  Undo the gene‑wise variance scaling
    # ------------------------------------------------------------------
    imputed = imputed / gene_scale_factors  # broadcasting (cells × genes)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse variance‑stabilising transform → back to *fractional* counts
    # ------------------------------------------------------------------
    X_imputed_frac = _vst_inverse(imputed, offset)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Rescale fractions to the original library sizes (raw‑like counts)
    # ------------------------------------------------------------------
    cell_sums = X_imputed_frac.sum(axis=1)          # current per‑cell totals
    scale_factors = raw_libsize / (cell_sums + eps)  # shape (cells,)
    X_imputed_counts = X_imputed_frac * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Gentle post‑hoc gene‑wise shrinkage (keeps column sums realistic)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed_counts = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed_counts,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Optional blending of a tiny fraction of the raw matrix
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed_counts = (1.0 - blend) * X_imputed_counts + blend * X_raw

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Zero‑out sub‑single‑molecule entries (helps Poisson loss)
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed_counts[X_imputed_counts < min_nonzero] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Final safety clip
    # ------------------------------------------------------------------
    X_imputed_counts = np.clip(X_imputed_counts, 0, None)

    if verbose:
        total = X_imputed_counts.sum()
        print(
            f"[magic_denoise] shape={X_imputed_counts.shape}, "
            f"total_counts={total:.2f}, min={X_imputed_counts.min():.3f}, "
            f"max={X_imputed_counts.max():.3f}"
        )

    return X_imputed_counts
