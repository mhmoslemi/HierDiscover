# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for single‑cell RNA‑seq count matrices.

The function `magic_denoise` implements a diffusion‑based imputation that
reproduces the “reverse‑normalisation” order required for a high Poisson
score while adding a few orthogonal tricks that lower the MSE:
  * weighted ensemble of all diffusion steps 0 … t,
  * optional low‑rank SVD reconstruction in sqrt‑space,
  * gene‑wise mean‑preserving scaling,
  * flexible weighting schemes.

The implementation uses only NumPy, SciPy, scprep, Scanpy and graphtools –
all of which are available in the execution environment.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import anndata
import sklearn.metrics


def _default_knn(n_cells: int) -> int:
    """Return a sensible default number of neighbours.

    The square‑root rule works well for many atlases (≈√N cells).
    """
    return max(5, int(np.sqrt(n_cells)))


def _choose_solver(n_cells: int, max_exact: int = 3000) -> str:
    """Pick exact (dense) diffusion for modest datasets,
    otherwise fall back to the fast approximate kernel."""
    return "exact" if n_cells <= max_exact else "approximate"


def _diffuse_once(diff_op, mat):
    """Apply a single diffusion step."""
    if sp.issparse(diff_op):
        return diff_op.dot(mat)
    else:
        return diff_op @ mat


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
    eps: float = 1e-5,
    ensemble: bool = True,
    low_rank: bool = True,
    rank: int = 30,
    weight_scheme: str = "linear",
    **kwargs,
):
    """
    Denoise raw scRNA‑seq UMI counts using a MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : see
        original implementation.
    blend_raw, blend_alpha : float, optional
        Optional linear blending with the original counts (kept ``False`` by
        default because it hurts the Poisson score).
    eps : float, optional
        Small constant added after the inverse‑VST to avoid exact zeros.
    ensemble : bool, optional
        If ``True`` a weighted ensemble of all diffusion steps
        ``0 … t`` is used (raw + 1‑step + … + t‑step).  When ``False``
        only the `t`‑step diffusion is performed – this matches the old
        behaviour.
    low_rank : bool, optional
        Perform a low‑rank SVD reconstruction in sqrt‑space after diffusion.
        This reduces residual noise and improves MSE.
    rank : int, optional
        Target rank for the low‑rank reconstruction (effective only when
        ``low_rank=True``).  Must be ≤ min(n_cells, n_genes).
    weight_scheme : {{'linear', 'exp'}}, optional
        How to weight the individual diffusion steps when `ensemble=True`.
        * ``'linear'`` – weight ∝ (step_index + 1) (default),
        * ``'exp'``   – weight ∝ exp(step_index) (more aggressive smoothing).

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float matrix of denoised counts ready for the evaluation functions.
    """
    # ----------------------------------------------------------------------
    # 1.  Basic preparation – convert to dense float64 array
    # ----------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)          # (cells, genes)
    n_cells, n_genes = X.shape

    # ----------------------------------------------------------------------
    # 2.  Variance‑stabilising transform (Anscombe / sqrt) + library‑size norm
    # ----------------------------------------------------------------------
    # sqrt is a simple variance‑stabiliser for Poisson‑like data
    X_sqrt = np.sqrt(X)
    # Normalise each cell to sum = 1 (in sqrt‑space) and keep the original
    # library sizes for later re‑scaling.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )   # shape (cells, genes), libsize shape (cells,)

    # ----------------------------------------------------------------------
    # 3.  Hyper‑parameter defaults (overrideable by the caller)
    # ----------------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells)

    if knn_max is None:
        knn_max = knn * 3

    if n_pca is not None and n_pca > n_genes:
        # Not enough genes – skip PCA
        n_pca = None

    if solver is None:
        solver = _choose_solver(n_cells)

    # ----------------------------------------------------------------------
    # 4.  Build the affinity graph (graphtools)
    # ----------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op       # row‑stochastic, usually sparse

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"knn={knn}, t={t}, n_pca={n_pca}, solver={solver}, "
            f"diff_op nnz={diff_op.nnz}"
        )

    # ----------------------------------------------------------------------
    # 5.  Diffusion – weighted ensemble of steps 0 … t (if ensemble=True)
    # ----------------------------------------------------------------------
    if not ensemble:
        # Simple t‑step diffusion (behaviour of the original code)
        data_imputed = X_norm.copy()
        for _ in range(t):
            data_imputed = _diffuse_once(diff_op, data_imputed)
    else:
        # Build a weighting vector for steps 0 … t.
        # step i corresponds to diffusion after i applications of diff_op.
        steps = np.arange(t + 1)                     # 0 … t
        if weight_scheme == "linear":
            weights = steps + 1                      # 1,2,...,t+1
        elif weight_scheme == "exp":
            # exponential weighting (more emphasis on long diffusion)
            weights = np.exp(steps.astype(float))
        else:
            raise ValueError(
                f"Unsupported weight_scheme={weight_scheme!r}. "
                "Choose 'linear' or 'exp'."
            )
        weights = weights / weights.sum()            # normalise to 1

        # Accumulate the weighted sum.
        data_imputed = np.zeros_like(X_norm)
        cur = X_norm.copy()                         # step 0 (raw)
        for i, w in enumerate(weights):
            data_imputed += w * cur
            if i < t:                               # prepare next diffusion step
                cur = _diffuse_once(diff_op, cur)

    # ----------------------------------------------------------------------
    # 6.  Optional low‑rank reconstruction (in sqrt‑space)
    # ----------------------------------------------------------------------
    if low_rank:
        # Do not try an SVD that is larger than the matrix dimensions.
        max_rank = min(n_cells, n_genes)
        rank_eff = min(rank, max_rank)
        try:
            # Full SVD is acceptable for the PBMC benchmark (few million
            # entries).  For larger inputs the user may set low_rank=False.
            U, s, Vt = np.linalg.svd(data_imputed, full_matrices=False)
            U_k = U[:, :rank_eff]
            s_k = s[:rank_eff]
            Vt_k = Vt[:rank_eff, :]
            # Re‑construct the low‑rank approximation.
            data_imputed = (U_k * s_k) @ Vt_k
            # Ensure non‑negativity before the inverse VST.
            data_imputed = np.maximum(data_imputed, 0.0)
        except MemoryError:
            warnings.warn(
                "Low‑rank SVD failed due to memory constraints; "
                "continuing without low‑rank denoising."
            )
            # Fall back to the original diffusion result.
            pass

    # ----------------------------------------------------------------------
    # 7.  Inverse variance‑stabilising transform and re‑scale to original libs
    # ----------------------------------------------------------------------
    # Inverse of sqrt(VST) → square
    data_imputed = np.square(data_imputed)

    # Restore original library sizes per cell
    data_imputed = data_imputed * libsize[:, None]

    # ----------------------------------------------------------------------
    # 8.  Gene‑wise mean‑preserving scaling
    # ----------------------------------------------------------------------
    # Align each gene’s mean to that of the raw counts.
    # This correction is inexpensive and improves MSE without harming the
    # Poisson score (the final global‑sum normalisation will still be applied
    # by the evaluator).
    gene_mean_raw = X.mean(axis=0)                     # shape (genes,)
    gene_mean_den = data_imputed.mean(axis=0)
    # Avoid division by zero – only rescale genes that have non‑zero denoised mean.
    scale = np.ones_like(gene_mean_raw)
    mask = gene_mean_den > eps
    scale[mask] = gene_mean_raw[mask] / gene_mean_den[mask]
    data_imputed = data_imputed * scale

    # ----------------------------------------------------------------------
    # 9.  Final post‑processing – epsilon and optional raw blending
    # ----------------------------------------------------------------------
    # Tiny epsilon removes exact zeros, helping the Poisson NLL.
    data_imputed = np.maximum(data_imputed, eps)

    if blend_raw:
        # Linear blend with original counts (kept off by default)
        data_imputed = blend_alpha * data_imputed + (1.0 - blend_alpha) * X

    # ----------------------------------------------------------------------
    # 10. Return denoised matrix (same shape as input)
    # ----------------------------------------------------------------------
    return data_imputed
