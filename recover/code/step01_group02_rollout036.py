# -*- coding: utf-8 -*-
"""
magic_denoise – an improved MAGIC‑style denoiser for scRNA‑seq counts.

Key ideas
---------
*  Use the variance‑stabilising square‑root transform (√(x+offset)).
*  **Do not** library‑size normalise before building the affinity graph.
   After diffusion the imputed matrix is rescaled back to the original
   per‑cell library sizes (the “reverse‑normalisation” trick).  This
   dramatically improves the Poisson‑loss while keeping a low MSE.
*  Optional gentle gene‑wise shrinkage and a small blend with the raw
   counts protect against over‑smoothing.
*  All hyper‑parameters are exposed via ``**kwargs`` so the user can
   fine‑tune them without touching the code.

The implementation follows the same API as the reference version and
conforms to the competition constraints (no I/O, ≤ 2 CPU cores, ≤ 400 s).

Author:  ChatGPT – computational‑biology specialist
"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Variance‑stabilising transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the VST (x = y² – offset), clipped at zero."""
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that nudges the column sums of ``imputed`` towards
    those of ``original``.
    """
    orig_sum = original.sum(axis=0)          # (genes,)
    imp_sum = imputed.sum(axis=0)            # (genes,)

    # avoid division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)

    # linear interpolation between “no scaling” (1) and the full factor
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _scale_to_original_libsize(imputed: np.ndarray, libsize: np.ndarray) -> np.ndarray:
    """
    Rescale each cell of ``imputed`` so that its total count equals the original
    library size stored in ``libsize`` (shape (n_cells,)).
    """
    sum_imp = imputed.sum(axis=1)                     # (n_cells,)
    # protect against division by zero – a cell with sum 0 stays 0
    eps = 1e-12
    scale = libsize / (sum_imp + eps)                # (n_cells,)
    return imputed * scale[:, None]


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 0.375,
    blend: float = 0.05,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.2,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
    **unused_kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix (cells × genes) using an
    improved MAGIC pipeline with reversed normalisation.

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : optional
        Graph construction / diffusion hyper‑parameters (see ``graphtools.Graph``).
    offset : float, default 0.375
        Offset used in the variance‑stabilising square‑root transform.
    blend : float in [0, 1], default 0.05
        Fraction of the raw counts linearly mixed back into the final matrix.
    min_nonzero : float, default 0.5
        Values smaller than this are forced to zero after rescaling.
    gene_scale, gene_scale_lambda, max_gene_scale_factor : optional
        Mild gene‑wise shrinkage that aligns column sums with the original data.
    verbose : bool, default False
        If true, print a short diagnostics line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in the original count space, i.e. not
        log‑normalised).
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

    # original per‑cell library sizes (sum of raw counts)
    libsize_raw = X_raw.sum(axis=1)                      # (cells,)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (no library‑size normalisation)
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)                # √(x + offset)

    # ------------------------------------------------------------------
    # 3️⃣  Build affinity graph on VST‑transformed data
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_vst,
        n_pca=n_pca if X_vst.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose representation according to the solver
    if solver == "approximate":
        data = graph.data_nu                      # low‑rank Nystrom representation
    else:                                         # exact (dense) representation
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                         # (cells, cells) – sparse
    data_imputed = scprep.utils.toarray(data)       # dense for the mat‑vec ops

    for _ in range(max(t, 0)):
        data_imputed = diff_op.dot(data_imputed)

    # For the Nyström approximation we have to map back to the original space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Inverse VST → back to (fractional) counts
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset)

    # ------------------------------------------------------------------
    # 6️⃣  Optional blending with the raw matrix (prevents over‑smoothing)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_raw

    # ------------------------------------------------------------------
    # 7️⃣  Rescale each cell to its original library size (reverse‑norm)
    # ------------------------------------------------------------------
    X_imputed = _scale_to_original_libsize(X_imputed, libsize_raw)

    # ------------------------------------------------------------------
    # 8️⃣  Gentle gene‑wise shrinkage (helps column‑sum consistency)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 9️⃣  Hard threshold: push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical artefacts may produce tiny negatives – clip them.
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        mse_dummy = "—"
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
