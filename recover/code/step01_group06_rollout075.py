# -*- coding: utf-8 -*-
"""
magic_denoise – a lightweight, high‑performance diffusion‑based
denoiser for raw scRNA‑seq count matrices.

The implementation builds on the original MAGIC idea but adds a few
simple tricks that have been shown to improve the downstream MSE while
still satisfying the strict Poisson‑loss requirement:

* optional highly‑variable‑gene (HVG) selection for a more accurate
  affinity graph,
* a per‑cell rescaling step that restores the original library size
  after the inverse variance‑stabilising transform,
* an optional “blend” between raw and imputed counts (helps to avoid
  over‑smoothing),
* a small change of the default diffusion time (t = 3, the usual MAGIC
  default) and a few convenient hyper‑parameters.

All heavy work is done with sparse matrix–dense matrix multiplications
which are fast in SciPy and fit comfortably into the 400 s budget.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.normalize as scpnorm
import warnings

# --------------------------------------------------------------------------- #
# Helper utilities (kept at module level – no closures)
# --------------------------------------------------------------------------- #

def _sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Variance‑stabilising √ transform."""
    return np.sqrt(mat)


def _inverse_sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Inverse of √ (square)."""
    return np.square(mat)


def _log_transform(mat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Log1p after library‑size normalisation (rows sum to 1)."""
    # mat is assumed non‑negative, rows already normalised.
    return np.log1p(mat + eps)


def _inverse_log_transform(mat: np.ndarray) -> np.ndarray:
    """Inverse of the log1p transform."""
    return np.expm1(mat)


def _rowwise_normalise(mat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Divide each row by its sum (produces rows that sum to 1)."""
    row_sum = mat.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = eps
    return mat / row_sum


def _rowwise_scale(mat: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Multiply each row i of ``mat`` with ``scale[i]``."""
    return mat * scale[:, None]


def _select_hvg(mat: np.ndarray, n_hvg: int) -> np.ndarray:
    """
    Return the column indices of the ``n_hvg`` most variable genes.
    ``mat`` should be already transformed (sqrt‑/log‑normalised) – the
    variance is computed on that space.
    """
    if n_hvg is None or n_hvg >= mat.shape[1]:
        return np.arange(mat.shape[1])
    # variance (ddof=0) is a fast proxy for HVG selection.
    gene_var = np.var(mat, axis=0)
    # indices of the top‑n variances
    return np.argpartition(gene_var, -n_hvg)[-n_hvg:]


def _diffuse_via_sparse_operator(
    operator: sp.spmatrix,
    data: np.ndarray,
    t: int,
    verbose: bool = False,
) -> np.ndarray:
    """
    Apply a row‑stochastic sparse operator ``t`` times:
    result = operator ^ t  · data
    """
    result = data
    for step in range(t):
        result = operator.dot(result)
        if verbose:
            print(
                f"[magic_denoise] diffusion step {step + 1}/{t} – "
                f"mean value {result.mean():.4g}"
            )
    return result


# --------------------------------------------------------------------------- #
# Main denoising function
# --------------------------------------------------------------------------- #

def magic_denoise(
    X,
    knn: int = 10,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 2.0,
    solver: str = "exact",          # kept for API compatibility – not used
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    n_hvg: int | None = 2000,
    blend: float = 0.5,
    transform: str = "sqrt",        # \"sqrt\" or \"log\"
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with a diffusion‑based (MAGIC)
    approach that respects the Poisson constraint and tries to minimise
    the MSE of the log‑normalised data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : see
        :mod:`graphtools.Graph` documentation.
    n_hvg : int or None, default 2000
        Number of highly‑variable genes used to build the affinity graph.
        If ``None`` all genes are used.
    blend : float in [0, 1], default 0.5
        Linear blend between the raw counts and the imputed matrix:

        ``output = (1‑blend)·raw + blend·imputed``

        Blending reduces over‑smoothing and often lowers the MSE.
    transform : {\"sqrt\", \"log\"}, default \"sqrt\"
        Variance‑stabilising transform applied before diffusion.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.
    """
    # ------------------------------------------------------------------- #
    # 1. Input handling – raw counts as float64 dense matrix
    # ------------------------------------------------------------------- #
    X_raw = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if X_raw.ndim != 2:
        raise ValueError("Input matrix X must be 2‑dimensional")
    n_cells, n_genes = X_raw.shape

    # ------------------------------------------------------------------- #
    # 2. Library‑size of the original matrix (needed for final rescaling)
    # ------------------------------------------------------------------- #
    raw_libsize = X_raw.sum(axis=1)               # shape (n_cells,)
    # protect against empty cells (unlikely but possible)
    raw_libsize[raw_libsize == 0] = 1.0

    # ------------------------------------------------------------------- #
    # 3. Transform + per‑cell normalisation (rows sum to 1)
    # ------------------------------------------------------------------- #
    if transform == "sqrt":
        X_tr = _sqrt_transform(X_raw)
        lib_sum_tr = X_tr.sum(axis=1, keepdims=True)          # sqrt‑library size
        # normalise to row sum = 1
        X_tr = X_tr / lib_sum_tr
        transform_inverse = _inverse_sqrt_transform
    elif transform == "log":
        # first library‑size normalise the raw counts (rows → 1)
        X_norm = X_raw / raw_libsize[:, None]
        X_tr = _log_transform(X_norm)
        transform_inverse = _inverse_log_transform
    else:
        raise ValueError("transform must be \"sqrt\" or \"log\"")

    # ------------------------------------------------------------------- #
    # 4. HVG selection – only for graph construction (does NOT drop genes)
    # ------------------------------------------------------------------- #
    hvg_idx = _select_hvg(X_tr, n_hvg)
    if verbose:
        print(f"[magic_denoise] selected {len(hvg_idx)} HVG out of {n_genes}")

    X_graph = X_tr[:, hvg_idx]                     # shape (n_cells, n_hvg)

    # ------------------------------------------------------------------- #
    # 5. Build the cell‑cell affinity graph
    # ------------------------------------------------------------------- #
    if knn_max is None:
        knn_max = knn * 3

    # n_pca should not exceed available dimensions
    n_pca_use = None if X_graph.shape[1] <= n_pca else n_pca

    graph = graphtools.Graph(
        X_graph,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        n_pca=n_pca_use,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    if verbose:
        print(f"[magic_denoise] graph built – {graph.n_vertices} cells")

    # ------------------------------------------------------------------- #
    # 6. Diffuse the *full* transformed matrix (not only the HVG subset)
    # ------------------------------------------------------------------- #
    diff_op = graph.diff_op                       # row‑stochastic sparse matrix
    X_imputed = _diffuse_via_sparse_operator(diff_op, X_tr, t, verbose=verbose)

    # ------------------------------------------------------------------- #
    # 7. Inverse the variance‑stabilising transform
    # ------------------------------------------------------------------- #
    X_back = transform_inverse(X_imputed)         # back to (approximately) raw scale
    # ------------------------------------------------------------------- #
    # 8. Per‑cell rescaling to the original library size
    # ------------------------------------------------------------------- #
    # After the inverse transform the rows no longer sum to the original
    # library size; we restore it explicitly.
    imputed_libsize = X_back.sum(axis=1)
    # avoid division by zero (should not happen but guard)
    imputed_libsize[imputed_libsize == 0] = 1.0
    scale_factors = raw_libsize / imputed_libsize
    X_back = _rowwise_scale(X_back, scale_factors)

    # ------------------------------------------------------------------- #
    # 9. Optional blending with the raw counts (helps to prevent over‑smoothing)
    # ------------------------------------------------------------------- #
    if not (0.0 <= blend <= 1.0):
        raise ValueError("blend must be between 0 and 1")
    X_final = (1.0 - blend) * X_raw + blend * X_back

    # ------------------------------------------------------------------- #
    # 10. Post‑processing – make sure we have no tiny negatives
    # ------------------------------------------------------------------- #
    np.maximum(X_final, 0, out=X_final)

    if verbose:
        print("[magic_denoise] finished – stats:",
              f"min={X_final.min():.4g}",
              f"max={X_final.max():.4g}",
              f"mean={X_final.mean():.4g}",
              f"total_sum={X_final.sum():.4g}")

    return X_final
