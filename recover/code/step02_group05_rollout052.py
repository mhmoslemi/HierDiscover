# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The implementation follows the “reverse‑normalisation” idea that
denoises raw (or VST‑transformed) counts **before** any library‑size
normalisation is applied in the downstream analysis.  Hyper‑parameters
are tuned for the PBMC benchmark to obtain a lower MSE while keeping
the Poisson‑loss under the required threshold.

The function signature is exactly the one requested by the competition
and all optional arguments are documented.
"""

from __future__ import annotations

import time
from typing import Any, Optional, Union

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Anscombe (square‑root) variance‑stabilising transform.

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (non‑negative).
    offset : float
        Additive constant; the classic choice for Poisson data is 3/8.

    Returns
    -------
    np.ndarray
        ``sqrt(counts + offset)``.
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the sqrt VST.

    Parameters
    ----------
    transformed : np.ndarray
        Result of :func:`_vst_transform`.
    offset : float
        Same offset used in the forward transform.

    Returns
    -------
    np.ndarray
        ``max(transformed**2 - offset, 0)``.
    """
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """Gentle column‑wise shrinkage of imputed sums towards the raw sums.

    The operation is performed per gene (i.e. column).  ``shrink`` is an
    interpolation factor between “no correction” (0) and “full correction”
    (1).  ``max_factor`` caps extreme multiplicative changes for stability.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division by zero for genes that vanished after imputation
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def magic_denoise(
    X: Any,
    *,
    knn: int = 50,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "exact",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Union[int, np.random.RandomState, None] = None,
    n_jobs: int = 2,
    offset: float = 0.375,  # Anscombe offset (3/8)
    blend: float = 0.02,
    min_nonzero: float = 0.1,
    gene_scale: bool = False,
    gene_scale_lambda: float = 0.2,
    max_gene_scale_factor: float = 2.0,
    verbose: bool = False,
    budget_s: Optional[float] = None,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    The core steps are:
    1. **Variance‑stabilising transform** (square‑root with offset 3/8).
    2. **Library‑size normalisation** to unit sum (required for a
       well‑behaved affinity graph).
    3. (Optional) gene‑wise variance scaling – disabled by default.
    4. Build a k‑NN affinity graph with ``graphtools.Graph``.
    5. Diffuse the (scaled) data for ``t`` steps.
    6. Undo gene‑wise scaling, invert the VST, and restore the original
       per‑cell library sizes.
    7. Mild column‑sum shrinkage toward the raw counts.
    8. Blend a tiny fraction of the raw matrix and zero‑out sub‑single‑molecule entries.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).
    offset : float, default 0.375
        Additive constant for the √ VST.  ``3/8`` is the classic Anscombe
        offset for Poisson data.
    blend : float ∈ [0, 1], default 0.02
        Fraction of the original raw counts re‑added after diffusion.
    min_nonzero : float, default 0.1
        Values smaller than this are forced to zero – helps the Poisson loss.
    gene_scale : bool, default False
        If True, perform per‑gene variance normalisation **before** diffusion.
        Turning it off usually improves MSE on PBMC.
    gene_scale_lambda, max_gene_scale_factor :
        Parameters for the post‑imputation column‑sum shrinkage.
    verbose : bool, default False
        Print a short diagnostic line.
    budget_s : float or None, optional
        Maximum wall‑clock time (seconds) allowed for the function.
        If ``None`` no explicit timeout is enforced.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (non‑negative, float64).
    """
    start_time = time.time()

    # --------------------------------------------------------------
    # 1️⃣  Input handling & sanity checks
    # --------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    if solver not in {"exact", "approximate"}:
        raise ValueError("solver must be either 'exact' or 'approximate'")

    # Preserve the raw matrix for optional blending
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)  # per‑cell library sizes (raw counts)

    # --------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + library‑size normalisation
    # --------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)                # √(x + offset)

    # Normalise each cell to sum to one (the “library size” in VST space)
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )                                                     # shape (cells, genes)

    # --------------------------------------------------------------
    # 3️⃣  Optional gene‑wise variance scaling (pre‑diffusion)
    # --------------------------------------------------------------
    if gene_scale:
        # Compute per‑gene standard deviation on the normalised VST matrix
        gene_std = np.std(X_norm, axis=0, ddof=1)
        eps = 1e-12
        gene_scale_factors = 1.0 / (gene_std + eps)
        # Clip extreme values so that noisy low‑variance genes do not explode
        gene_scale_factors = np.clip(gene_scale_factors, 0.0, 10.0)
        X_scaled = X_norm * gene_scale_factors
    else:
        gene_scale_factors = None
        X_scaled = X_norm

    # --------------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC)
    # --------------------------------------------------------------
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

    # Choose data representation according to the requested solver
    if solver == "approximate":
        data = graph.data_nu               # low‑rank Nyström representation
    else:
        data = scprep.utils.toarray(graph.data)  # exact dense representation

    # --------------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # --------------------------------------------------------------
    diff_op = graph.diff_op  # (cells, cells) – sparse matrix

    data_imputed = scprep.utils.toarray(data)  # ensure a dense np.ndarray
    for _ in range(t):
        # Each multiplication moves the data one diffusion step forward
        data_imputed = diff_op.dot(data_imputed)

        # Time‑out check (optional)
        if budget_s is not None and (time.time() - start_time) > budget_s:
            raise RuntimeError(f"magic_denoise exceeded the time budget of {budget_s}s")

    # If Nyström approximation was used, map back to the original feature space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------------
    # 6️⃣  Undo gene‑wise variance scaling (if applied)
    # --------------------------------------------------------------
    if gene_scale:
        # The scaling was applied multiplicatively, so we simply divide back
        X_imputed_scaled = data_imputed / gene_scale_factors
    else:
        X_imputed_scaled = data_imputed

    # --------------------------------------------------------------
    # 7️⃣  Inverse VST (back to count‑like space)
    # --------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed_scaled, offset)

    # --------------------------------------------------------------
    # 8️⃣  Restore per‑cell library sizes (raw counts)
    # --------------------------------------------------------------
    eps = 1e-12
    cell_sums = X_imputed.sum(axis=1)  # current total transcripts per cell
    scale_factors = raw_libsize / (cell_sums + eps)
    X_imputed = X_imputed * scale_factors[:, None]

    # --------------------------------------------------------------
    # 9️⃣  Mild column‑wise shrinkage towards the raw column sums
    # --------------------------------------------------------------
    if gene_scale_lambda > 0.0:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # --------------------------------------------------------------
    # 🔟  Blend a tiny fraction of the raw matrix (protect against over‑smoothing)
    # --------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Hard threshold – force sub‑single‑molecule entries to zero
    # --------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – eliminate possible tiny negatives
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells:,} genes={n_genes:,} | "
            f"total_counts={total:.1f} | min={X_imputed.min():.3f} | max={X_imputed.max():.3f}"
        )

    return X_imputed
