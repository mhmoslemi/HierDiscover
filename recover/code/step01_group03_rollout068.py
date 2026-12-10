# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count data.

The function follows the same public signature as the reference implementation
but corrects the inverse variance‑stabilising transform and adds a few
lightweight refinements that lower the MSE while keeping the Poisson loss
below the required threshold.
"""

from __future__ import annotations

import warnings
import numpy as np
import scipy.sparse as sp
import graphtools
import scprep

# ----------------------------------------------------------------------
# Helper utilities (top‑level, no closures)
# ----------------------------------------------------------------------


def _default_knn(n_cells: int) -> int:
    """Default number of nearest neighbours (square‑root rule)."""
    return max(5, int(np.sqrt(n_cells)))


def _choose_solver(n_cells: int, max_exact: int = 3000) -> str:
    """Pick an exact or approximate diffusion operator."""
    return "exact" if n_cells <= max_exact else "approximate"


def _apply_diffusion(diff_op: sp.spmatrix | np.ndarray,
                     data: np.ndarray,
                     n_steps: int) -> np.ndarray:
    """
    Apply a row‑stochastic diffusion operator ``n_steps`` times.

    Parameters
    ----------
    diff_op : sparse matrix or dense ndarray (shape n_cells × n_cells)
        The diffusion operator (row‑stochastic).
    data : ndarray (shape n_cells × n_genes)
        Matrix to be diffused.
    n_steps : int
        Number of diffusion steps (t). ``0`` returns ``data`` unchanged.

    Returns
    -------
    ndarray
        Diffused matrix (same shape as ``data``).
    """
    if n_steps <= 0:
        return data

    result = data
    if sp.issparse(diff_op):
        for _ in range(n_steps):
            result = diff_op.dot(result)
    else:
        for _ in range(n_steps):
            result = diff_op @ result
    return result


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int | None = None,
    t: int = 3,
    n_pca: int | None = 50,
    solver: str | None = None,
    decay: float = 1,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    blend_raw: bool = False,
    blend_scale: float = 0.0,
    eps: float = 1e-5,
    ensemble: bool = True,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq UMI counts with a diffusion‑based MAGIC approach.

    The pipeline is:

    1. Square‑root variance‑stabilising transform.
    2. Library‑size normalisation in √‑space (rows sum to one).
    3. Build a k‑NN affinity graph (graphtools).
    4. Diffuse the normalised matrix (short diffusion + longer diffusion).
    5. Invert the VST **correctly** (multiply by the √‑library size **before**
       squaring) and re‑scale each cell to its original total UMI count.
    6. Optional expression‑dependent blending with the raw matrix.
    7. Return a dense ``float64`` matrix ready for the evaluation functions.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (UMI‑counts).  May be dense or sparse.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose,
    blend_raw, blend_scale, eps, ensemble : see documentation of the original
    implementation.  ``blend_scale`` controls the strength of expression‑dependent
    blending when ``blend_raw=True`` (default disables blending).

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).
    """
    # ---------------------------------------------------------------
    # 1️⃣  Load data as dense float64 array
    # ---------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X.shape

    # ---------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (√) + per‑cell √‑library normalisation
    # ---------------------------------------------------------------
    X_sqrt = np.sqrt(X)                                 # √‑VST
    # Normalise each cell to sum = 1 in √‑space and keep the original √‑sums.
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )   # X_norm rows sum to 1, libsize_sqrt shape (cells,)

    # ---------------------------------------------------------------
    # 3️⃣  Default hyper‑parameters
    # ---------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells)

    if knn_max is None:
        knn_max = knn * 3

    if n_pca is not None and n_pca > n_genes:
        n_pca = None  # skip PCA when it would keep more dimensions than genes

    if solver is None:
        solver = _choose_solver(n_cells)

    # ---------------------------------------------------------------
    # 4️⃣  Build the affinity graph (graphtools)
    # ---------------------------------------------------------------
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
    diff_op = graph.diff_op   # row‑stochastic (sparse or dense)

    if verbose:
        nnz = diff_op.nnz if sp.issparse(diff_op) else "dense"
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, knn={knn}, "
            f"t={t}, n_pca={n_pca}, solver={solver}, diff_op nnz={nnz}"
        )

    # ---------------------------------------------------------------
    # 5️⃣  Diffusion – short (t=1) + long (t steps) ensemble
    # ---------------------------------------------------------------
    short = _apply_diffusion(diff_op, X_norm, 1)          # one step
    long = _apply_diffusion(diff_op, X_norm, t)          # t steps

    if ensemble:
        # Weight the longer diffusion proportionally to the diffusion time.
        w_long = float(t) / (t + 1) if t > 0 else 0.0
        w_short = 1.0 - w_long
        diffused = w_short * short + w_long * long
    else:
        diffused = long

    # ---------------------------------------------------------------
    # 6️⃣  Inverse VST – **multiply before squaring**
    # ---------------------------------------------------------------
    # Convert back from normalised √‑space to per‑cell √‑counts.
    sqrt_counts = diffused * libsize_sqrt[:, None]       # (cells, genes)

    # Inverse of the √‑transform → counts.
    counts = np.square(sqrt_counts)                      # (cells, genes)

    # ---------------------------------------------------------------
    # 7️⃣  Re‑scale each cell to its original total UMI count
    # ---------------------------------------------------------------
    total_counts_original = X.sum(axis=1)                # (cells,)
    total_counts_imputed = counts.sum(axis=1)            # (cells,)

    # Compute a safe per‑cell scaling factor.
    scale = np.where(
        total_counts_imputed > 0,
        total_counts_original / total_counts_imputed,
        1.0,
    )
    counts = counts * scale[:, None]

    # ---------------------------------------------------------------
    # 8️⃣  Small epsilon to avoid exact zeros (helps Poisson NLL)
    # ---------------------------------------------------------------
    if eps > 0:
        counts = np.maximum(counts, eps)

    # ---------------------------------------------------------------
    # 9️⃣  Optional expression‑dependent blending with the raw matrix
    # ---------------------------------------------------------------
    if blend_raw:
        if blend_scale > 0:
            # Weight high‑expressed genes more heavily towards the raw counts.
            weight = X / (X + blend_scale)           # ∈ [0, 1]
        else:
            # Simple uniform blend if no scale is provided.
            weight = 0.5
        counts = weight * X + (1.0 - weight) * counts

    # ---------------------------------------------------------------
    # 🔟  Return the denoised matrix
    # ---------------------------------------------------------------
    return counts
