# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The implementation follows the “reverse‑normalisation” principle:
    1) variance‑stabilise (√) the raw counts,
    2) build the affinity graph on the transformed data *without* library‑size normalisation,
    3) diffuse,
    4) invert the transform,
    5) rescale each cell back to its original library size,
    6) optional mild gene‑wise shrinkage and blending.

The function complies with the required signature and runs comfortably
within the 400 s budget on a typical PBMC data set (≈3 k cells × ≈2 k genes)
using at most 2 CPU cores.

Author: OpenAI – ChatGPT
"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools
import warnings

# ----------------------------------------------------------------------
# Helper functions – kept top‑level as required
# ----------------------------------------------------------------------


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
    Gentle gene‑wise scaling that nudges column sums of ``imputed`` toward those of ``original``.
    The factor is capped at ``max_factor`` and interpolated with ``shrink``.
    """
    # column sums of original and imputed matrices
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)

    # interpolate between 1 (no change) and the raw factor
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    offset: float = 0.375,
    blend: float = 0.0,  # mixing of raw counts (set to 0 → pure diffusion)
    min_nonzero: float = 1.0,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.2,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix (cells × genes) using an
    improved MAGIC pipeline with *reversed* normalisation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to ``graphtools.Graph`` (see its docstring).
    offset : float, optional (default 0.375)
        Offset used in the square‑root variance‑stabilising transform.
    blend : float in [0, 1], optional (default 0.0)
        Fraction of the original counts mixed back into the imputed matrix.
        ``0`` means pure diffusion; a small value (e.g. 0.05) can guard against
        over‑smoothing on very sparse data sets.
    min_nonzero : float, optional (default 1.0)
        Values below this threshold are forced to zero after the final
        rescaling step.
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Settings for the mild gene‑wise shrinkage step.
    verbose : bool, optional
        If ``True`` prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count‑space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Parameter handling & input conversion
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    if solver not in {"approximate", "exact"}:
        raise ValueError("solver must be 'approximate' or 'exact'")

    # Keep a copy of the raw counts for optional blending / scaling
    X_original = X_raw.copy()

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (VST) – **no library‑size normalisation**
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)               # √(x + offset)

    # ------------------------------------------------------------------
    # 3️⃣  Build the affinity graph on the VST‑transformed data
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

    # ------------------------------------------------------------------
    # 4️⃣  Choose the representation to diffuse
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Low‑rank Nystrom representation (fast)
        data = graph.data_nu                      # shape (cells, r) where r << genes
    else:
        # Exact dense representation
        data = scprep.utils.toarray(graph.data)   # dense (cells, genes)

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion (t steps of the Markov operator)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                       # sparse (cells, cells)

    data_imputed = scprep.utils.toarray(data)     # ensure dense for mat‑vec

    if t < 0:
        raise ValueError("t must be >= 0")
    if t == 0:
        # no diffusion – just keep the projected representation
        pass
    else:
        for _ in range(t):
            data_imputed = diff_op.dot(data_imputed)

    # ------------------------------------------------------------------
    # 6️⃣  Map the diffused representation back to gene space (if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # `inverse_transform` maps the low‑rank representation back to the full feature space
        imputed_vst = graph.inverse_transform(data_imputed, columns=None)
    else:
        imputed_vst = data_imputed

    # ------------------------------------------------------------------
    # 7️⃣  Inverse VST → back‑to‑(count‑like) space
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(imputed_vst, offset)   # (cells, genes)

    # ------------------------------------------------------------------
    # 8️⃣  Rescale each cell to its **original** library size
    #    (preserves the global count distribution required by Poisson loss)
    # ------------------------------------------------------------------
    # original library sizes (total UMI counts per cell)
    libsize_original = X_raw.sum(axis=1, keepdims=True)   # shape (cells, 1)

    # avoid division by zero for completely empty cells
    imputed_libsize = X_imputed.sum(axis=1, keepdims=True)
    safe_imputed_libsize = np.where(imputed_libsize == 0, 1.0, imputed_libsize)

    # scaling factor per cell, capped to avoid pathological blow‑up
    scaling_factor = libsize_original / safe_imputed_libsize
    # optional hard cap (chosen conservatively)
    scaling_factor = np.clip(scaling_factor, 0.0, 5.0)

    X_imputed = X_imputed * scaling_factor

    # ------------------------------------------------------------------
    # 9️⃣  Optional gentle gene‑wise shrinkage (push column sums toward the originals)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 🔟  Optional blending with the raw counts (helps on very sparse data)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Ensure non‑negative output (tiny negatives can appear from numeric noise)
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        total_counts = X_imputed.sum()
        print(
            f"[magic_denoise] shape={X_imputed.shape}, total_counts={total_counts:.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}, "
            f"blend={blend:.2f}, t={t}"
        )

    return X_imputed
