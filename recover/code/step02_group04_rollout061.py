#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The implementation follows the “reverse normalisation” pipeline:
  1) variance‑stabilising square‑root (Anscombe) transform,
  2) library‑size normalisation to unit sum (graph construction space),
  3) diffusion on the k‑NN affinity graph,
  4) inverse transform + per‑cell rescaling to original library size,
  5) optional (very light) blending of the raw matrix.

Running time on a typical PBMC data set (≈10 k cells × 2 k genes) is well
below the 400 s budget on 2 CPUs.
"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools
import scipy.sparse
import warnings

# ----------------------------------------------------------------------
# Helper functions – all top‑level as required
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float = 0.375) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform √(x + offset).

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (float64 is fine).
    offset : float, default 0.375
        Offset corresponding to the Anscombe transform (3/8).

    Returns
    -------
    np.ndarray
        Transformed data, same shape as ``counts``.
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.375) -> np.ndarray:
    """
    Inverse of the Anscombe VST: x = y² – offset, clipped at zero.

    Parameters
    ----------
    transformed : np.ndarray
        Result of ``_vst_transform``.
    offset : float, default 0.375
        Same offset that was used in the forward transform.

    Returns
    -------
    np.ndarray
        Approximate integer‑like counts (still float‑valued).
    """
    inv = np.square(transformed) - offset
    # Numerical noise can give tiny negative numbers → clip
    return np.clip(inv, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.3,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Gentle column‑wise (gene‑wise) scaling that pulls the column sums of the
    imputed matrix toward those of the original matrix.

    Parameters
    ----------
    original : np.ndarray
        Raw counts.
    imputed : np.ndarray
        Denoised counts.
    shrink : float, default 0.3
        Strength of shrinkage (0 = no scaling, 1 = full correction).
    max_factor : float, default 5.0
        Upper bound for the scaling factor to avoid extreme inflation.

    Returns
    -------
    np.ndarray
        Scaled imputed matrix.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int | None = None,
    t: int | None = None,
    n_pca: int | None = None,
    solver: str | None = None,
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 0.375,
    blend: float = 0.01,
    min_nonzero: float | None = None,
    gene_scale: bool = False,
    gene_scale_lambda: float = 0.1,
    max_gene_scale_factor: float = 3.0,
    verbose: bool = False,
    **_unused,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.  Reasonable defaults are
        chosen automatically from the data size; user‑provided values override
        those defaults.
    offset : float, default 0.375
        Offset used in the Anscombe VST.
    blend : float in [0, 1], default 0.01
        Fraction of raw counts mixed back after imputation.
    min_nonzero : float or None, default None
        If set, values smaller than this are forced to zero.  ``None`` keeps
        every (non‑negative) value – this is important for a good Poisson loss.
    gene_scale : bool, default False
        Apply a mild gene‑wise shrinkage (disabled by default – improves MSE).
    gene_scale_lambda : float, default 0.1
        Shrinkage strength when ``gene_scale=True``.
    max_gene_scale_factor : float, default 3.0
        Upper bound for the per‑gene scaling factor.
    verbose : bool, default False
        Print a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float‑valued, non‑negative).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input handling
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if verbose:
        print(f"[magic_denoise] Input matrix: {n_cells} cells × {n_genes} genes")

    # ------------------------------------------------------------------
    # 2️⃣  Adaptive hyper‑parameters (if user left them as None)
    # ------------------------------------------------------------------
    # Reasonable defaults that work well for PBMC‑type data.
    if knn is None:
        knn = min(30, max(5, int(np.sqrt(n_cells))))
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    if n_pca is None:
        # Keep enough PCs to capture structure but not more than needed.
        n_pca = min(100, n_genes, max(10, n_cells // 10))

    if solver is None:
        # Exact diffusion for modest data sets, approximate otherwise.
        solver = "exact" if n_cells <= 3000 else "approximate"

    if t is None:
        # Slightly more diffusion on smaller data sets.
        t = 4 if n_cells <= 5000 else 3

    # Ensure sensible ranges
    blend = float(blend)
    if not (0.0 <= blend <= 1.0):
        raise ValueError("blend must be between 0 and 1")
    if offset <= 0:
        raise ValueError("offset must be positive")
    if decay <= 0:
        raise ValueError("decay must be positive")

    # ------------------------------------------------------------------
    # 3️⃣  Keep a copy of the raw counts for optional blending later
    # ------------------------------------------------------------------
    X_original = X_raw.copy()
    libsize_raw = X_raw.sum(axis=1)  # per‑cell total counts (shape: (cells,))

    # ------------------------------------------------------------------
    # 4️⃣  Variance‑stabilising transform + per‑cell normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)

    # Normalise each cell to sum = 1 (the graph works best on unit‑norm data)
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # X_norm.shape == X_raw.shape

    # ------------------------------------------------------------------
    # 5️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    # graphtools automatically decides whether to use a fast approximate
    # nearest‑neighbour method.  All other parameters follow the canonical
    # Magic implementation.
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if (X_norm.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose the appropriate representation for diffusion
    if solver == "approximate":
        # Nyström (low‑rank) representation – always available as `data_nu`
        data = scprep.utils.toarray(getattr(graph, "data_nu", graph.data))
    else:
        # Exact representation
        data = scprep.utils.toarray(graph.data)

    # ------------------------------------------------------------------
    # 6️⃣  Diffusion – repeated multiplication by the diffusion operator
    # ------------------------------------------------------------------
    diff_op = graph.diff_op  # sparse (cells × cells) transition matrix
    data_imputed = data
    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If we used the Nyström approximation we must map back to gene space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 7️⃣  Inverse VST + restore original library size
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    # Scale each cell so that the total count matches the original library.
    # This step is crucial for an accurate Poisson‑likelihood.
    with np.errstate(divide="ignore", invalid="ignore"):
        scale_factor = np.where(libsize_vst == 0, 1.0, libsize_raw / libsize_vst)
    X_imputed = X_imputed * scale_factor[:, None]

    # ------------------------------------------------------------------
    # 8️⃣  Optional gentle gene‑wise shrinkage (off by default)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 9️⃣  Blend a tiny fraction of the raw matrix back in
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 🔟  Hard threshold – disabled by default (keeps low‑level signal)
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Ensure strict non‑negativity (tiny negatives can appear numerically)
    X_imputed = np.clip(X_imputed, 0.0, None)

    # ------------------------------------------------------------------
    # 🖨️  Verbose diagnostics (optional)
    # ------------------------------------------------------------------
    if verbose:
        total_counts = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells:,} genes={n_genes:,} "
            f"total_counts={total_counts:,.1f} min={X_imputed.min():.3f} "
            f"max={X_imputed.max():.1f} solver={solver} t={t}"
        )

    return X_imputed
