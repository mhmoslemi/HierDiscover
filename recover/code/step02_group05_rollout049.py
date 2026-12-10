# -*- coding: utf-8 -*- 
"""
magic_denoise – an improved MAGIC‑style denoiser for raw scRNA‑seq count matrices.

The function follows the “reverse‑normalisation” pipeline that
  1) variance‑stabilises the raw counts,
  2) normalises cell‑wise,
  3) builds a cell‑cell affinity graph,
  4) diffuses the signal,
  5) inverts the transform and rescales to the original library size.

All steps are deliberately lightweight, use only the allowed libraries
(numpy, scipy, scikit‑learn, scprep, graphtools, scanpy) and run well inside the
400 s budget on a 2‑CPU machine.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scipy

# ----------------------------------------------------------------------
# Helper functions – all are defined at module level (no closures)
# ----------------------------------------------------------------------


def _anscombe_transform(counts: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """Anscombe variance‑stabilising transform √(x + 3/8)."""
    return np.sqrt(counts + offset)


def _anscombe_inverse(transformed: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """Inverse of the Anscombe transform: x = y² – 3/8 (clipped at 0)."""
    return np.clip(np.square(transformed) - offset, 0, None)


def _gene_scale_factors(
    X_norm: np.ndarray,
    detection_weight: float = 0.2,
    max_factor: float = 10.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Compute gene‑wise scaling factors.

    * 1/std gives higher weight to low‑variance genes.
    * (1/detection)**detect_weight further damps genes that are rarely detected.
    * The result is clipped to ``max_factor`` to avoid exploding values.
    """
    gene_std = np.std(X_norm, axis=0, ddof=1)
    detection = np.mean(X_norm > 0, axis=0)  # fraction of cells in which gene is present

    # combine the two ingredients
    scale = 1.0 / (gene_std + eps)
    detection_factor = (1.0 / (detection + eps)) ** detection_weight
    scale = scale * detection_factor
    scale = np.clip(scale, 0, max_factor)
    return scale


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that pushes column sums of ``imputed`` towards
    those of ``original``. ``shrink`` interpolates between no scaling (1.0)
    and the full correction, while ``max_factor`` caps extreme changes.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "approximate",  # "approximate" or "exact"
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 1,
    offset: float = 3.0 / 8.0,
    blend: float = 0.05,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 3.0,
    detection_scaling: float = 0.2,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see :class:`graphtools.Graph`).
    offset : float, default 3/8
        Offset for the Anscombe variance‑stabilising transform.
    blend : float ∈ [0, 1], default 0.05
        Fraction of the original raw matrix mixed back into the final result.
    min_nonzero : float, default 0.5
        Values below this threshold are set to zero after the library‑size
        back‑scaling step (helps the Poisson loss).
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Mild gene‑wise shrinkage to keep column sums close to the raw data.
    detection_scaling : float, default 0.2
        Exponent controlling how much the per‑gene detection rate influences the
        gene‑wise scaling (larger → stronger down‑weighting of sparsely detected genes).
    verbose : bool, default False
        If true, prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Convert input to dense float64 and sanity‑check dimensions
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the raw matrix – needed for blending and for the final
    # library‑size rescaling step.
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)  # (cells,)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Anscombe) + row normalisation
    # ------------------------------------------------------------------
    X_vst = _anscombe_transform(X_raw, offset=offset)   # √(x + offset)

    # Normalise each cell to unit library size (the “virtual” library for VST)
    # The helper returns the normalised matrix and the original row‑sums; we only need
    # the normalised matrix.
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # shape (cells, genes), rows sum to 1

    # ------------------------------------------------------------------
    # 3️⃣  Gene‑wise variance + detection scaling
    # ------------------------------------------------------------------
    if gene_scale:
        gene_factors = _gene_scale_factors(
            X_norm, detection_weight=detection_scaling, max_factor=10.0
        )
        X_scaled = X_norm * gene_factors  # broadcasting over rows
    else:
        gene_factors = np.ones(n_genes, dtype=X_norm.dtype)
        X_scaled = X_norm

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell affinity graph (MAGIC core)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op  # sparse (cells × cells) transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion
    # ------------------------------------------------------------------
    # Two possible pathways
    if solver == "approximate":
        # Nyström low‑rank representation – cheap, fully compatible with the
        # original MAGIC implementation.
        data = graph.data_nu  # (cells, n_components)
        for _ in range(t):
            data = diff_op.dot(data)
        # Map back to the original gene space
        X_imputed_scaled = graph.inverse_transform(data, columns=None)
    else:
        # Exact diffusion on the full (scaled) matrix – still cheap because the
        # multiplication uses the *sparse* diff_op.
        X_imputed_scaled = X_scaled.copy()
        for _ in range(t):
            X_imputed_scaled = diff_op.dot(X_imputed_scaled)

    # ------------------------------------------------------------------
    # 6️⃣  Undo gene‑wise scaling
    # ------------------------------------------------------------------
    X_imputed_scaled = X_imputed_scaled / gene_factors  # broadcasting

    # ------------------------------------------------------------------
    # 7️⃣  Inverse VST – back to count‑like space
    # ------------------------------------------------------------------
    X_imputed = _anscombe_inverse(X_imputed_scaled, offset=offset)

    # ------------------------------------------------------------------
    # 8️⃣  Re‑scale each cell to its original raw library size
    # ------------------------------------------------------------------
    eps = 1e-12
    cell_sums = X_imputed.sum(axis=1)  # current totals per cell
    scale_factors = raw_libsize / (cell_sums + eps)
    X_imputed = X_imputed * scale_factors[:, None]  # broadcast over genes

    # ------------------------------------------------------------------
    # 9️⃣  Optional mild gene‑wise shrinkage (keeps column sums realistic)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 🔟  Blend a tiny fraction of the raw matrix (guards against over‑smoothing)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Hard threshold – force sub‑single‑molecule entries to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – eliminate possible tiny negatives
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
