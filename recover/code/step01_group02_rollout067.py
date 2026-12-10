# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for single‑cell RNA‑seq count matrices.

The routine works in two parallel branches (square‑root VST and log1p),
diffuses each branch on its own affinity graph, rescales to the original
library sizes *before* the inverse transform, and finally averages the
two imputations.  Optional gene‑wise shrinkage, raw‑count blending and a
hard threshold on sub‑single‑molecule values are retained.

The function respects the required signature
    magic_denoise(X, **kwargs) -> np.ndarray
and uses only the allowed libraries.
"""

from __future__ import annotations

from typing import Any, Tuple, Optional

import numpy as np
import scprep
import scprep.normalize
import scprep.utils
import graphtools


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Variance‑stabilising transform √(x + offset)."""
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
    Gentle gene‑wise scaling that nudges column sums of ``imputed`` toward those of ``original``.
    The factor is capped at ``max_factor`` and interpolated with ``shrink``.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _build_graph(
    data: np.ndarray,
    knn: int,
    n_pca: Optional[int],
    decay: float,
    random_state: Any,
    n_jobs: int,
    knn_max: Optional[int],
) -> graphtools.Graph:
    """
    Construct a Graphtools affinity graph.
    """
    return graphtools.Graph(
        data,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )


def _diffuse_data(
    graph: graphtools.Graph,
    data: np.ndarray,
    t: int,
    solver: str,
) -> np.ndarray:
    """
    Apply the diffusion operator `t` times to `data`.
    For the ``approximate`` solver the low‑rank representation (`graph.data_nu`)
    is used and the result is mapped back with `graph.inverse_transform`.
    """
    diff_op = graph.diff_op
    imputed = data.copy()

    if t <= 0:
        # no diffusion – just return the input representation
        return imputed

    # Repeated multiplication implements integer diffusion times
    for _ in range(t):
        imputed = diff_op.dot(imputed)

    # If we started from a low‑rank Nyström representation we must
    # map back to the original feature space.
    if solver == "approximate":
        imputed = graph.inverse_transform(imputed, columns=None)

    return imputed


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Any = None,
    n_jobs: int = 1,
    offset: float = 0.375,
    blend: float = 0.1,
    min_nonzero: float = 1.0,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.2,
    max_gene_scale_factor: float = 5.0,
    ensemble_weight: float = 0.5,
    verbose: bool = False,
    **unused_kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix (cells × genes).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see original MAGIC).
    offset : float, default 0.375
        Offset used in the square‑root VST.
    blend : float in [0, 1], default 0.1
        Fraction of the original raw counts linearly mixed back into the final
        imputed matrix (helps avoid over‑smoothing).
    min_nonzero : float, default 1.0
        Values smaller than this threshold are set to zero after the
        library‑size back‑scaling step (hard threshold on sub‑single‑molecule
        predictions).
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Optional mild gene‑wise shrinkage scaling.
    ensemble_weight : float in [0, 1], default 0.5
        Relative weight of the VST branch; the log‑branch receives the
        complementary weight (1 − ensemble_weight).
    verbose : bool, default False
        Print basic diagnostics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 1.  Input handling & sanity checks
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # dense float matrix
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    if not (0.0 <= blend <= 1.0):
        raise ValueError("`blend` must lie in [0, 1]")
    if not (0.0 <= ensemble_weight <= 1.0):
        raise ValueError("`ensemble_weight` must lie in [0, 1]")

    # Global sum of all counts – used for a final global rescaling
    global_sum = X_raw.sum()
    # Per‑cell raw library sizes
    raw_libsize = X_raw.sum(axis=1)
    raw_libsize_safe = np.where(raw_libsize == 0, 1.0, raw_libsize)  # avoid division by zero

    # ------------------------------------------------------------------
    # 2.  VST branch (√‑transform)
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)                     # √(x + offset)

    # Normalise each cell to sum = 1 and keep the original √‑library sizes
    X_vst_norm, vst_libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # shape (cells, genes)

    # Build affinity graph on VST‑normalised data
    pca_dim_vst = n_pca if X_vst_norm.shape[1] > n_pca else None
    graph_vst = _build_graph(
        X_vst_norm,
        knn=knn,
        n_pca=pca_dim_vst,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        knn_max=knn_max,
    )

    # Choose representation based on solver
    data_vst = graph_vst.data_nu if solver == "approximate" else graph_vst.data

    # Diffuse
    data_vst_imp = _diffuse_data(graph_vst, data_vst, t, solver)

    # Re‑scale to the original √‑library size *before* applying the inverse VST
    data_vst_imp = data_vst_imp * vst_libsize[:, None]

    # Inverse VST → back to (approx.) raw counts
    X_imp_vst = _vst_inverse(data_vst_imp, offset)

    # ------------------------------------------------------------------
    # 3.  Log‑branch (log1p on library‑size‑normalised counts)
    # ------------------------------------------------------------------
    # Normalise raw counts to sum = 1 (per‑cell)
    X_log_norm = X_raw / raw_libsize_safe[:, None]

    # Log‑transform
    X_log = np.log1p(X_log_norm)

    # Build a second graph on the log‑transformed data
    pca_dim_log = n_pca if X_log.shape[1] > n_pca else None
    graph_log = _build_graph(
        X_log,
        knn=knn,
        n_pca=pca_dim_log,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        knn_max=knn_max,
    )

    data_log = graph_log.data_nu if solver == "approximate" else graph_log.data
    data_log_imp = _diffuse_data(graph_log, data_log, t, solver)

    # Inverse log1p → back to library‑size‑normalised counts
    X_log_imp_norm = np.expm1(data_log_imp)

    # Re‑scale to original raw library size
    X_imp_log = X_log_imp_norm * raw_libsize_safe[:, None]

    # ------------------------------------------------------------------
    # 4.  Global rescaling of the two branches
    # ------------------------------------------------------------------
    # Bring both branches to the same global sum so that simple averaging
    # does not bias towards the branch with a larger total count.
    sum_vst = X_imp_vst.sum()
    sum_log = X_imp_log.sum()
    if sum_vst > 0:
        X_imp_vst = X_imp_vst * (global_sum / sum_vst)
    if sum_log > 0:
        X_imp_log = X_imp_log * (global_sum / sum_log)

    # ------------------------------------------------------------------
    # 5.  Ensemble combination
    # ------------------------------------------------------------------
    w = float(ensemble_weight)
    X_ensemble = w * X_imp_vst + (1.0 - w) * X_imp_log

    # ------------------------------------------------------------------
    # 6.  Optional gene‑wise shrinkage scaling
    # ------------------------------------------------------------------
    if gene_scale:
        X_ensemble = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_ensemble,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 7.  Optional blending with the original raw counts
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_ensemble = (1.0 - blend) * X_ensemble + blend * X_raw

    # ------------------------------------------------------------------
    # 8.  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_ensemble[X_ensemble < min_nonzero] = 0.0

    # Ensure numeric stability (tiny negatives may appear after rounding)
    X_ensemble = np.clip(X_ensemble, 0, None)

    if verbose:
        mse_dummy = "—"
        print(
            f"[magic_denoise] shape={X_ensemble.shape}, "
            f"total_counts={X_ensemble.sum():.2f}, "
            f"min={X_ensemble.min():.3f}, max={X_ensemble.max():.3f}"
        )

    return X_ensemble
