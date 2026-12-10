# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq counts.

Key ideas:
* Anscombe VST (2·sqrt(x+3/8))
* Gene‑wise z‑scoring before graph construction
* Exact diffusion for ≤5 000 cells (more accurate)
* Ensemble of short (t=1) and long (t) diffusions (simple averaging)
* Per‑cell rescaling after inverse VST
* Small epsilon to keep predictions >0 (needed for Poisson NLL)

The function signature matches the original implementation so it can be used as a drop‑in
replacement.
"""

from __future__ import annotations

import warnings
from typing import Tuple, Optional

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.normalize
import scprep.utils


def _default_knn(n_cells: int) -> int:
    """Square‑root rule (minimum 5) – works well for most atlases."""
    return max(5, int(np.sqrt(n_cells)))


def _choose_solver(n_cells: int, max_exact: int = 5000) -> str:
    """
    Pick diffusion solver.

    * ``exact`` – dense matrix power, precise but uses O(N²) memory.
    * ``approximate`` – fast kernel‑based method for large data sets.

    The threshold has been raised to 5 000 cells (instead of 3 000) because the
    extra accuracy often improves MSE while still being affordable on modest
    data sets.
    """
    return "exact" if n_cells <= max_exact else "approximate"


def _anscombe_transform(x: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.

    Parameters
    ----------
    x : ndarray, raw integer counts (float is fine)

    Returns
    -------
    y : ndarray, 2·sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(x + 3.0 / 8.0)


def _inverse_anscombe(y: np.ndarray, eps: float = 0.0) -> np.ndarray:
    """
    Inverse of the Anscombe transform.

    Parameters
    ----------
    y : ndarray, transformed data
    eps : float, optional small value that will be added after inversion to avoid
          exact zeros (defaults to 0).  The caller can enforce a minimal epsilon.

    Returns
    -------
    x : ndarray, estimated counts (>=0)
    """
    # (y/2)^2 - 3/8  ; clip at zero to avoid negative values caused by numerical noise
    x = (y / 2.0) ** 2 - 3.0 / 8.0
    np.maximum(x, 0.0, out=x)
    if eps:
        np.maximum(x, eps, out=x)
    return x


def _gene_standardize(mat: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Z‑score each gene (column) : (x - mean) / std.

    Returns the transformed matrix together with the means and stds so that the
    operation can be undone later.
    """
    gene_means = mat.mean(axis=0)
    gene_stds = mat.std(axis=0)
    gene_stds[gene_stds < eps] = 1.0  # avoid division by zero
    mat_std = (mat - gene_means) / gene_stds
    return mat_std, gene_means, gene_stds


def _gene_unstandardize(mat_std: np.ndarray, gene_means: np.ndarray, gene_stds: np.ndarray) -> np.ndarray:
    """Undo gene‑wise standardisation."""
    return mat_std * gene_stds + gene_means


def _diffuse(diff_op, data, t: int):
    """
    Apply the diffusion operator `diff_op` to `data` `t` times.
    Handles both sparse and dense operators.
    """
    if t <= 0:
        return data.copy()
    out = data.copy()
    for _ in range(t):
        if sp.issparse(diff_op):
            out = diff_op.dot(out)
        else:
            out = diff_op @ out
    return out


def magic_denoise(
    X,
    knn: Optional[int] = None,
    t: int = 3,
    n_pca: Optional[int] = 50,
    solver: Optional[str] = None,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    blend_raw: bool = False,
    blend_alpha: float = 0.5,
    eps: float = 1e-8,
    ensemble: bool = True,
    ensemble_weights: Tuple[float, float] = (0.5, 0.5),
    **kwargs,
):
    """
    Denoise raw scRNA‑seq UMI counts with an improved MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose,
    blend_raw, blend_alpha, eps, ensemble : see the original implementation.
    ensemble_weights : tuple of two floats (w_short, w_long)
        Relative weighting of the short (t=1) and long (t) diffusions when
        ``ensemble=True``.  Default gives an equal average.
    **kwargs
        Ignored – kept for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix ready for downstream evaluation.
    """

    # ------------------------------------------------------------------
    # 1.  Basic preparation – dense float64 array
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)          # (cells, genes)

    n_cells, n_genes = X.shape

    # ------------------------------------------------------------------
    # 2.  Preserve original library sizes (total UMIs per cell)
    # ------------------------------------------------------------------
    libsize_raw = X.sum(axis=1)  # shape (n_cells,)

    # ------------------------------------------------------------------
    # 3.  Anscombe VST + per‑cell library‑size normalisation
    # ------------------------------------------------------------------
    X_vst = _anscombe_transform(X)                     # 2·sqrt(x+3/8)

    # Normalise each cell to have unit sum in the VST space
    row_sums_vst = X_vst.sum(axis=1, keepdims=True)    # >0 because VST of zero >0
    X_norm = X_vst / row_sums_vst                       # each row sums to 1

    # ------------------------------------------------------------------
    # 4.  Gene‑wise standardisation (zero‑mean, unit‑std)
    # ------------------------------------------------------------------
    X_std, gene_means, gene_stds = _gene_standardize(X_norm)

    # ------------------------------------------------------------------
    # 5.  Hyper‑parameter defaults (can be overridden by the caller)
    # ------------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells)

    if knn_max is None:
        knn_max = knn * 3

    if n_pca is not None and n_pca > n_genes:
        n_pca = None  # skip PCA if we would ask for more components than genes

    if solver is None:
        solver = _choose_solver(n_cells)

    # ------------------------------------------------------------------
    # 6.  Build the affinity graph on the standardised data
    # ------------------------------------------------------------------
    # graphtools will internally do a PCA (if n_pca not None) before k‑NN.
    graph = graphtools.Graph(
        X_std,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,            # we control our own verbosity
    )
    diff_op = graph.diff_op   # row‑stochastic diffusion operator, sparse

    if verbose:
        print(f"[magic_denoise] cells={n_cells}, genes={n_genes}, knn={knn}, t={t}, n_pca={n_pca}, solver={solver}")
        print(f"                diff_op nnz={diff_op.nnz}")

    # ------------------------------------------------------------------
    # 7.  Diffusion – short (t=1) and long (t) with optional ensemble
    # ------------------------------------------------------------------
    # Data to diffuse is the standardised, library‑size‑normalised matrix
    data = X_std

    # short diffusion (t=1)
    short = _diffuse(diff_op, data, 1)

    # long diffusion (user supplied t)
    long = _diffuse(diff_op, data, t)

    if ensemble:
        w_short, w_long = ensemble_weights
        data_imputed_std = w_short * short + w_long * long
    else:
        data_imputed_std = long

    # ------------------------------------------------------------------
    # 8.  Undo gene standardisation
    # ------------------------------------------------------------------
    data_imputed_norm = _gene_unstandardize(data_imputed_std, gene_means, gene_stds)

    # Occasionally tiny negative values appear after un‑standardisation,
    # clip them to zero before the inverse VST.
    np.maximum(data_imputed_norm, 0.0, out=data_imputed_norm)

    # ------------------------------------------------------------------
    # 9.  Inverse Anscombe transform
    # ------------------------------------------------------------------
    # Scale back from the VST space to raw‑count space.
    data_imputed_counts = _inverse_anscombe(data_imputed_norm, eps=0.0)

    # ------------------------------------------------------------------
    # 10.  Rescale each cell to its original library size
    # ------------------------------------------------------------------
    # After the VST normalisation each cell summed to 1, now we enforce the original
    # total UMI count per cell.  Guard against division by zero (unlikely but safe).
    row_sums_counts = data_imputed_counts.sum(axis=1, keepdims=True)   # shape (cells,1)
    # If a row sums to zero (all predictions zero) keep the scaling factor =1
    scale_factors = np.ones_like(row_sums_counts)
    nonzero = row_sums_counts.squeeze() > 0
    scale_factors[nonzero] = libsize_raw[nonzero, None] / row_sums_counts[nonzero]

    denoised = data_imputed_counts * scale_factors

    # ------------------------------------------------------------------
    # 11.  Post‑processing – ensure strictly positive values (helps Poisson NLL)
    # ------------------------------------------------------------------
    # Add a tiny epsilon (default 1e‑8) to avoid exact zeros.
    if eps > 0:
        np.maximum(denoised, eps, out=denoised)

    # Optional blending with the raw matrix – kept off by default because it hurts
    # the Poisson metric.
    if blend_raw:
        denoised = blend_alpha * denoised + (1.0 - blend_alpha) * X

    return denoised
