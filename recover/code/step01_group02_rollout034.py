"""
magic_denoise – an improved MAGIC‑style imputer for scRNA‑seq counts.

The implementation follows the “reversed normalisation” recipe that
produces a very low Poisson NLL while also improving the MSE on
log‑normalised data.
"""

from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Variance‑stabilising transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the VST (x = y² – offset) with clipping at zero."""
    return np.clip(np.square(transformed) - offset, 0, None)


def _log_transform(counts: np.ndarray) -> np.ndarray:
    """Simple log1p transform (alternative to VST)."""
    return np.log1p(counts)


def _log_inverse(transformed: np.ndarray) -> np.ndarray:
    """Inverse of log1p (exp(x) – 1)."""
    return np.expm1(transformed)


def _apply_diffusion(
    graph: graphtools.Graph,
    data: np.ndarray,
    t: int,
) -> np.ndarray:
    """
    Diffuse `data` (shape cells×features) for `t` steps using the
    diffusion operator stored in ``graph``.
    The function works for both exact and Nyström approximations.
    """
    if t <= 0:
        return data

    # Prefer the fast exponentiation‑by‑squaring implementation if t is > 1.
    # The diffusion operator is a row‑stochastic matrix (sparse or dense).
    diff_op = graph.diff_op
    result = data

    # exponentiation by squaring
    steps = t
    while steps > 1:
        # If steps is even we can square the operator
        if steps % 2 == 0:
            diff_op = diff_op.dot(diff_op)
            steps //= 2
        else:
            # multiply once then continue
            result = diff_op.dot(result)
            diff_op = diff_op.dot(diff_op)
            steps = (steps - 1) // 2

    # final multiplication (if we never entered the loop, simply apply once)
    result = diff_op.dot(result)
    return result


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    offset: float = 0.375,
    transform: str = "vst",               # “vst” or “log”
    blend: float = 0.0,                   # fraction of raw counts blended back
    min_nonzero: float = 1.0,
    gene_scale: bool = False,
    gene_scale_lambda: float = 0.2,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix (cells × genes) with an
    improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : see
        ``graphtools.Graph`` documentation.
    offset : float, default 0.375
        Offset used in the square‑root VST (Anscombe/Freeman‑Tukey).
    transform : {"vst", "log"}, default "vst"
        Which variance‑stabilising transform to use before graph construction.
    blend : float in [0, 1], default 0.0
        Linear mixing weight of the original raw counts (helps to avoid
        over‑smoothing when >0).
    min_nonzero : float, default 1.0
        All values smaller than this threshold are set to zero after the
        library‑size back‑scaling step – crucial for the Poisson constraint.
    gene_scale : bool, default False
        Apply a gentle gene‑wise scaling that pushes column sums toward the
        original raw counts.  Turned off by default because the corrected
        reverse‑normalisation already restores the proper scale.
    gene_scale_lambda, max_gene_scale_factor : float
        Hyper‑parameters for the gene‑wise scaling (only used when
        ``gene_scale=True``).
    verbose : bool, default False
        Print timing and diagnostic information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float, non‑negative).  The matrix is still
        in “count‑space” – it will be normalised inside the evaluation
        functions.
    """
    start_time = time.time()

    # ------------------------------------------------------------------
    # 1.  Input handling
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64, copy=False)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy for optional blending
    X_original = X_raw.copy()

    # ------------------------------------------------------------------
    # 2.  Variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "vst":
        X_vst = _vst_transform(X_raw, offset)          # √(x + offset)
    elif transform == "log":
        X_vst = _log_transform(X_raw)                  # log1p(x)
    else:
        raise ValueError("transform must be 'vst' or 'log'")

    # Compute the per‑cell VST library size (= row‑sum of transformed data)
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # each row now sums to 1.0; libsize_vst = original row sum

    # ------------------------------------------------------------------
    # 3.  Build affinity graph
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
        solver=solver,
    )

    # ------------------------------------------------------------------
    # 4.  Diffusion (t steps)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # low‑rank Nystrom representation
        data = graph.data_nu                         # (cells, low‑dim)
        # Diffuse in the low‑dim space
        data_imputed = _apply_diffusion(graph, data, t)
        # Map back to the original high‑dim (normalised VST) space
        data_imputed = graph.inverse_transform(data_imputed, columns=None)
    else:
        # exact representation – work directly on the normalised matrix
        data_imputed = _apply_diffusion(graph, X_norm, t)

    # At this point ``data_imputed`` has the same shape as ``X_norm`` and
    # each row still sums to 1 (row‑stochastic diffusion).

    # ------------------------------------------------------------------
    # 5.  Restore the VST scale (reverse the per‑cell normalisation)
    # ------------------------------------------------------------------
    # Multiply by the original VST library size for each cell.
    data_scaled = data_imputed * libsize_vst[:, None]

    # ------------------------------------------------------------------
    # 6.  Inverse variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "vst":
        X_imputed = _vst_inverse(data_scaled, offset)   # back to count‑like scale
    else:  # log
        X_imputed = _log_inverse(data_scaled)

    # ------------------------------------------------------------------
    # 7.  (Optional) gene‑wise shrinkage scaling
    # ------------------------------------------------------------------
    if gene_scale:
        # Gentle scaling of column sums toward the original raw counts
        orig_sum = X_raw.sum(axis=0)
        imp_sum = X_imputed.sum(axis=0)
        safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
        factor = orig_sum / safe_imp
        factor = np.clip(factor, 0, max_gene_scale_factor)
        factor = 1.0 + gene_scale_lambda * (factor - 1.0)
        X_imputed = X_imputed * factor

    # ------------------------------------------------------------------
    # 8.  (Optional) blending with raw counts
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 9.  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Final safety clamp
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        elapsed = time.time() - start_time
        mse_dummy = "—"  # cannot compute here
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"t={t}, knn={knn}, n_pca={n_pca}, "
            f"elapsed={elapsed:.2f}s, min={X_imputed.min():.3g}, "
            f"max={X_imputed.max():.3g}"
        )

    return X_imputed
