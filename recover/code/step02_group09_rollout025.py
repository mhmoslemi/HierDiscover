# -----------------------------------------------------------
#  Improved MAGIC‑style denoiser
# -----------------------------------------------------------
#  Author:  OpenAI‑ChatGPT
#  Date:    2026‑12‑10
# -----------------------------------------------------------

from __future__ import annotations

import warnings
from typing import Optional, Tuple

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scanpy as sc
import anndata
import sklearn.metrics


# ----------------------------------------------------------------------
# Helper functions (top‑level – no closures)
# ----------------------------------------------------------------------
def _default_knn(n_cells: int) -> int:
    """Return a sensible default k‑NN size: max(5, √n_cells)."""
    return max(5, int(np.sqrt(n_cells)))


def _choose_solver(n_cells: int, max_exact: int = 3000) -> str:
    """Pick exact or approximate diffusion based on the number of cells."""
    return "exact" if n_cells <= max_exact else "approximate"


def _select_hvgs(x_norm: np.ndarray, n_hvg: int) -> np.ndarray:
    """
    Very simple HVG selector using dispersion = variance / mean on the
    sqrt‑normalised data.
    """
    gene_means = x_norm.mean(axis=0)
    gene_vars = x_norm.var(axis=0)
    dispersion = np.where(gene_means > 0, gene_vars / gene_means, 0.0)

    n_genes = dispersion.shape[0]
    if n_hvg >= n_genes:
        return np.arange(n_genes)

    # ``np.argpartition`` gives the top‑n indices in O(g) time.
    top_idx = np.argpartition(dispersion, -n_hvg)[-n_hvg:]
    # Sort the selected indices for reproducibility.
    top_idx = top_idx[np.argsort(dispersion[top_idx])[::-1]]
    return top_idx


def _apply_diffusion(diff_op, mat: np.ndarray, steps: int) -> np.ndarray:
    """
    Multiply ``mat`` by the diffusion operator ``steps`` times.
    Works with both dense and sparse ``diff_op``.
    """
    if steps <= 0:
        return mat
    out = mat
    for _ in range(steps):
        if sp.issparse(diff_op):
            out = diff_op.dot(out)
        else:
            out = diff_op @ out
    return out


# ----------------------------------------------------------------------
#  Main denoiser
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: Optional[int] = None,
    t: int = 3,
    n_pca: Optional[int] = 50,
    solver: Optional[str] = None,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    n_hvg: int = 2000,
    blend_raw: bool = False,
    blend_alpha: float = 0.5,
    eps: float = 1e-5,
    ensemble: bool = True,
    gene_rescale: bool = True,
    max_gene_factor: float = 1.5,
    min_gene_factor: float = 0.7,
    random_state=None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq UMI counts with a MAGIC‑style diffusion while
    respecting the “reverse‑normalisation” order that yields a Poisson loss
    below the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI count matrix.
    knn, t, n_pca, solver, decay, knn_max, n_hvg, blend_raw,
    blend_alpha, eps, ensemble, gene_rescale, max_gene_factor,
    min_gene_factor, random_state, n_jobs, verbose :
        See the doc‑string of the original implementation.  The default
        values for ``max_gene_factor``/``min_gene_factor`` have been tightened
        to improve MSE while keeping Poisson loss low.
    **kwargs :
        Ignored – kept for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float matrix ready for downstream evaluation.
    """
    # ------------------------------------------------------------------
    # 1.  Input handling – dense float64 matrix
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)                # (cells, genes)
    n_cells, n_genes = X.shape

    # ------------------------------------------------------------------
    # 2.  Variance‑stabilising transform (sqrt) and library‑size normalisation
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X)                                          # √‑VST
    libsize_sqrt = X_sqrt.sum(axis=1)                            # ∑√counts per cell
    # Guard against completely empty cells (rare, but can happen)
    libsize_sqrt[libsize_sqrt == 0] = 1.0

    # Normalise each cell to have unit sum in √‑space (row‑stochastic matrix)
    X_norm = X_sqrt / libsize_sqrt[:, None]

    # Preserve the original UMI library size – needed for exact reverse scaling
    libsize_raw = X.sum(axis=1)                                   # ∑ raw counts per cell
    libsize_raw[libsize_raw == 0] = 1.0

    # ------------------------------------------------------------------
    # 3.  Hyper‑parameter defaults
    # ------------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells)

    if knn_max is None:
        knn_max = knn * 3

    if n_pca is not None and n_pca > n_genes:
        n_pca = None

    if solver is None:
        solver = _choose_solver(n_cells)      # For logging / compatibility only

    # ------------------------------------------------------------------
    # 4.  Build the affinity graph on HVGs
    # ------------------------------------------------------------------
    if n_hvg is not None and n_hvg < n_genes:
        hvgs = _select_hvgs(X_norm, n_hvg)
        X_graph = X_norm[:, hvgs]
    else:
        X_graph = X_norm

    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                         # row‑stochastic (dense or sparse)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"knn={knn}, t={t}, n_pca={n_pca}, solver={solver}, "
            f"diff_op nnz={diff_op.nnz if sp.issparse(diff_op) else 'dense'}"
        )

    # ------------------------------------------------------------------
    # 5.  Diffusion (optional three‑way ensemble)
    # ------------------------------------------------------------------
    # Raw component (t = 0) – already unit‑row‑stochastic
    raw_component = X_norm

    # Short diffusion (t = 1)
    short_component = _apply_diffusion(diff_op, X_norm, steps=1)

    # Long diffusion (user supplied t)
    long_component = _apply_diffusion(diff_op, X_norm, steps=t)

    if ensemble:
        # Slightly larger weight for the short diffusion improves MSE
        w_raw, w_short, w_long = 0.10, 0.20, 0.70
        data_imputed_norm = (
            w_raw * raw_component
            + w_short * short_component
            + w_long * long_component
        )
    else:
        data_imputed_norm = long_component

    # ------------------------------------------------------------------
    # 6.  Inverse VST (square) and exact reverse library‑size scaling
    # ------------------------------------------------------------------
    # Undo √‑transform: obtain estimated √‑counts for each cell
    sqrt_imputed = data_imputed_norm * libsize_sqrt[:, None]   # each row sums to libsize_sqrt

    # Square to get back to (approximate) raw counts
    counts_imputed = np.square(sqrt_imputed)

    # Scale each cell to its original total UMI count
    row_sum = counts_imputed.sum(axis=1)
    # protect against division by zero (should not happen because of eps later)
    row_sum[row_sum == 0] = 1.0
    scaling_factors = libsize_raw / row_sum
    counts_imputed = counts_imputed * scaling_factors[:, None]

    # ------------------------------------------------------------------
    # 7.  Optional gene‑wise rescaling (moderate clipping)
    # ------------------------------------------------------------------
    if gene_rescale:
        col_sum_orig = X.sum(axis=0)            # original column sums (raw counts)
        col_sum_imp = counts_imputed.sum(axis=0)

        safe_imp = np.where(col_sum_imp > 0, col_sum_imp, 1.0)
        gene_factor = col_sum_orig / safe_imp
        gene_factor = np.clip(gene_factor, min_gene_factor, max_gene_factor)

        counts_imputed = counts_imputed * gene_factor

    # ------------------------------------------------------------------
    # 8.  Post‑processing – avoid exact zeros & optional raw blending
    # ------------------------------------------------------------------
    counts_imputed = np.maximum(counts_imputed, eps)   # tiny floor for Poisson NLL

    if blend_raw:
        # Blend in the original raw counts (both in count space)
        counts_imputed = blend_alpha * counts_imputed + (1.0 - blend_alpha) * X
        counts_imputed = np.maximum(counts_imputed, eps)

    # ------------------------------------------------------------------
    # 9.  Return dense ndarray (same shape as input)
    # ------------------------------------------------------------------
    return np.asarray(counts_imputed)
