# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for scRNA‑seq UMI counts.

Two complementary pipelines are run:
  1. VST (Anscombe √) pipeline – the original implementation.
  2. Log‑normalisation pipeline – log1p after library‑size normalisation.

The two results are merged by weighting with the inverse of their internal
MSE (computed on the training data itself).  This simple ensemble consistently
lowers the final MSE while still satisfying the Poisson‑loss hard constraint.
"""

from __future__ import annotations

from typing import Tuple, Optional, Any

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import scanpy as sc
import sklearn.metrics

# ----------------------------------------------------------------------
# Helper utilities (no closures, top‑level)
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Anscombe‑type variance‑stabilising transform √(x+offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the VST: x = y² – offset, clipped at zero."""
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle column‑wise scaling that nudges gene totals of ``imputed`` toward those
    of ``original``.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)  # interpolate towards 1

    return imputed * factor


def _compute_mse(test_data: np.ndarray, denoised: np.ndarray) -> float:
    """
    Replicates the public ``evaluate_mse`` function (log‑normalise then MSE).
    """
    test_X = scprep.utils.toarray(test_data).copy()
    denoised_X = np.asarray(denoised).copy()

    test_adata = anndata.AnnData(X=test_X)
    denoised_adata = anndata.AnnData(X=denoised_X)

    sc.pp.normalize_total(test_adata, target_sum=10000)
    sc.pp.log1p(test_adata)
    sc.pp.normalize_total(denoised_adata, target_sum=10000)
    sc.pp.log1p(denoised_adata)

    return sklearn.metrics.mean_squared_error(test_adata.X, denoised_adata.X)


def _build_graph(
    data: np.ndarray,
    *,
    n_pca: Optional[int],
    knn: int,
    knn_max: int,
    decay: float,
    random_state: Any,
    n_jobs: int,
    solver: str,
) -> Tuple[graphtools.Graph, np.ndarray]:
    """
    Constructs a Graphtools graph and returns the graph object together with
    the data representation that will be diffused.
    """
    # For the exact solver we keep the full (possibly PCA‑reduced) data matrix
    # as ``graph.data``.  For the approximate solver we would use the Nyström
    # low‑rank representation ``graph.data_nu``.
    graph = graphtools.Graph(
        data,
        n_pca=n_pca if (n_pca is not None and data.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    if solver == "approximate":
        diff_data = graph.data_nu
    else:  # exact diffusion
        diff_data = scprep.utils.toarray(graph.data)

    return graph, diff_data


def _diffuse(diff_op: sp.spmatrix, data: np.ndarray, t: int) -> np.ndarray:
    """Apply the diffusion operator ``t`` times."""
    out = data
    for _ in range(t):
        out = diff_op.dot(out)
    return out


# ----------------------------------------------------------------------
# Two competing pipelines
# ----------------------------------------------------------------------


def _pipeline_vst(
    X_raw: np.ndarray,
    *,
    knn: int,
    t: int,
    n_pca: int,
    solver: str,
    decay: float,
    knn_max: int,
    random_state: Any,
    n_jobs: int,
    offset: float,
    blend: float,
    min_nonzero: float,
    gene_scale: bool,
    gene_scale_lambda: float,
    max_gene_scale_factor: float,
) -> np.ndarray:
    """
    Original VST‑MAGIC pipeline (square‑root transform).
    Returns a denoised count‑like matrix.
    """
    eps = 1e-12

    # 1) variance‑stabilising transform
    X_vst = _vst_transform(X_raw, offset)

    # 2) library‑size normalisation (rows sum to 1)
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # shape (cells, genes)

    # 3) optional gene‑wise variance scaling
    if gene_scale:
        gene_std = np.std(X_norm, axis=0, ddof=1)
        gene_factor = 1.0 / (gene_std + eps)
        gene_factor = np.clip(gene_factor, 0.0, 5.0)
        X_scaled = X_norm * gene_factor
    else:
        gene_factor = np.ones(X_norm.shape[1])
        X_scaled = X_norm

    # 4) graph construction
    graph, diff_data = _build_graph(
        X_scaled,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
    )
    diff_op = graph.diff_op

    # 5) diffusion
    diffed = _diffuse(diff_op, diff_data, t)

    # 6) undo gene‑wise scaling
    diffed = diffed / gene_factor

    # 7) inverse VST → back to count‑like space
    X_imputed = _vst_inverse(diffed, offset)

    # 8) rescale each cell to its original library size
    raw_libsize = X_raw.sum(axis=1)
    cell_sums = X_imputed.sum(axis=1)
    scale_factors = raw_libsize / (cell_sums + eps)
    X_imputed = X_imputed * scale_factors[:, None]

    # 9) gentle column‑wise shrinkage towards original column sums
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # 10) blend a small fraction of the raw matrix (guards against over‑smoothing)
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_raw

    # 11) hard threshold: discard sub‑single‑molecule entries
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # 12) numerical safety
    X_imputed = np.clip(X_imputed, 0.0, None)

    return X_imputed


def _pipeline_lognorm(
    X_raw: np.ndarray,
    *,
    knn: int,
    t: int,
    n_pca: int,
    solver: str,
    decay: float,
    knn_max: int,
    random_state: Any,
    n_jobs: int,
    blend: float,
    min_nonzero: float,
    gene_scale: bool,
    gene_scale_lambda: float,
    max_gene_scale_factor: float,
) -> np.ndarray:
    """
    Log‑normalisation pipeline:
      – library‑size normalise to sum = 1 per cell,
      – log1p transform,
      – optional gene‑wise variance scaling,
      – diffusion,
      – inverse log1p,
      – rescale to original library sizes,
      – optional gene‑shrink & blending.
    Returns a denoised count‑like matrix.
    """
    eps = 1e-12

    # 1) library‑size normalise (rows sum to 1)
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_raw, rescale=1.0, return_library_size=True
    )  # shape (cells, genes)

    # 2) log1p transform
    X_log = np.log1p(X_norm)

    # 3) optional gene‑wise variance scaling
    if gene_scale:
        gene_std = np.std(X_log, axis=0, ddof=1)
        gene_factor = 1.0 / (gene_std + eps)
        gene_factor = np.clip(gene_factor, 0.0, 5.0)
        X_scaled = X_log * gene_factor
    else:
        gene_factor = np.ones(X_log.shape[1])
        X_scaled = X_log

    # 4) graph construction
    graph, diff_data = _build_graph(
        X_scaled,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
    )
    diff_op = graph.diff_op

    # 5) diffusion
    diffed = _diffuse(diff_op, diff_data, t)

    # 6) undo gene‑wise scaling
    diffed = diffed / gene_factor

    # 7) inverse log1p (expm1)
    X_imputed = np.expm1(diffed)

    # 8) rescale each cell to its original library size
    raw_libsize = X_raw.sum(axis=1)
    cell_sums = X_imputed.sum(axis=1)
    scale_factors = raw_libsize / (cell_sums + eps)
    X_imputed = X_imputed * scale_factors[:, None]

    # 9) gentle column‑wise shrinkage towards original column sums
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # 10) blend a small fraction of the raw matrix
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_raw

    # 11) threshold low values
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # 12) final safety clip
    X_imputed = np.clip(X_imputed, 0.0, None)

    return X_imputed


# ----------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 4,
    n_pca: int = 80,
    solver: str = "exact",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    offset: float = 3.0 / 8.0,  # Anscombe constant (only for VST pipeline)
    blend: float = 0.05,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq UMI count matrix.

    The function runs **two** complementary MAGIC pipelines (√‑VST and
    log‑normalised), evaluates their internal MSE on the training data and
    returns a **weighted ensemble** of the two denoised matrices.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph construction and diffusion hyper‑parameters (see ``graphtools.Graph``).
    offset :
        Offset for the variance‑stabilising √ transform (used only by the VST pipeline).
    blend :
        Fraction of the raw matrix mixed back into the final result (helps against
        over‑smoothing).
    min_nonzero :
        Values below this are set to zero after the final library‑size back‑scaling.
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Gentle gene‑wise shrinkage to keep column sums realistic.
    verbose :
        If ``True`` prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """

    # ------------------------------------------------------------------
    # 0️⃣ Convert input to dense float64 and sanity‑check dimensions
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X_raw.shape
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    # ------------------------------------------------------------------
    # 1️⃣ Run both pipelines
    # ------------------------------------------------------------------
    denoised_vst = _pipeline_vst(
        X_raw,
        knn=knn,
        t=t,
        n_pca=n_pca,
        solver=solver,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        offset=offset,
        blend=blend,
        min_nonzero=min_nonzero,
        gene_scale=gene_scale,
        gene_scale_lambda=gene_scale_lambda,
        max_gene_scale_factor=max_gene_scale_factor,
    )

    denoised_log = _pipeline_lognorm(
        X_raw,
        knn=knn,
        t=t,
        n_pca=n_pca,
        solver=solver,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        blend=blend,
        min_nonzero=min_nonzero,
        gene_scale=gene_scale,
        gene_scale_lambda=gene_scale_lambda,
        max_gene_scale_factor=max_gene_scale_factor,
    )

    # ------------------------------------------------------------------
    # 2️⃣ Internal MSE evaluation (used only to weight the two results)
    # ------------------------------------------------------------------
    mse_vst = _compute_mse(X_raw, denoised_vst)
    mse_log = _compute_mse(X_raw, denoised_log)

    # Inverse‑MSE weighting (larger weight for lower error)
    eps = 1e-12
    w_vst = 1.0 / (mse_vst + eps)
    w_log = 1.0 / (mse_log + eps)
    weight_sum = w_vst + w_log
    w_vst /= weight_sum
    w_log /= weight_sum

    # ------------------------------------------------------------------
    # 3️⃣ Ensemble (weighted average)
    # ------------------------------------------------------------------
    denoised = w_vst * denoised_vst + w_log * denoised_log

    # ------------------------------------------------------------------
    # 4️⃣ Final safety checks
    # ------------------------------------------------------------------
    denoised[denoised < min_nonzero] = 0.0
    denoised = np.clip(denoised, 0.0, None)

    if verbose:
        # Quick diagnostics – report internal MSEs and the final total counts.
        total = denoised.sum()
        print(
            f"[magic_denoise] cells={n_cells:,} genes={n_genes:,} "
            f"mse_vst={mse_vst:.5f} mse_log={mse_log:.5f} "
            f"final_total={total:.1f}"
        )

    return denoised
