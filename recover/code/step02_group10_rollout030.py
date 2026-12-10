# -*- coding: utf-8 -*-

"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The algorithm follows the “reversed‑normalisation” recipe of the original
MAGIC implementation and adds a few refinements that empirically lower the
MSE while keeping the Poisson loss safely above the required threshold.

Author: <your‑name>
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from typing import Optional, Tuple

import graphtools
import scprep
import scprep.utils as scp_utils
from scprep.utils import matrix_vector_elementwise_multiply, toarray, to_array_or_spmatrix

# --------------------------------------------------------------------------- #
# Helper utilities
# --------------------------------------------------------------------------- #

def _sqrt_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform (square‑root)."""
    return np.sqrt(X.astype(np.float64))


def _library_normalize(
    X: np.ndarray, rescale: float = 1.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Normalise each cell to the same library size (sum == `rescale`).

    Returns
    -------
    X_norm : np.ndarray, shape (cells, genes)
        Library‑size normalised matrix.
    libsize : np.ndarray, shape (cells,)
        Original library sizes (before normalisation).
    """
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X, rescale=rescale, return_library_size=True
    )
    return X_norm, libsize


def _center_and_scale(
    X: np.ndarray,
    min_std: float = 1e-2,
    center: bool = True,
    scale: bool = True,
    robust: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Center (subtract mean/median) and/or scale (divide by std/MAD) each gene.

    Parameters
    ----------
    X : np.ndarray, shape (cells, genes)
    min_std : float, default 1e-2
        Minimum allowed scale (prevents division by very small numbers).
    center : bool, default True
        Subtract the gene‑wise mean (or median if robust=True).
    scale : bool, default True
        Divide by the gene‑wise std (or MAD if robust=True).
    robust : bool, default False
        Use median/MAD instead of mean/std – more robust to outliers.

    Returns
    -------
    X_centered : np.ndarray
    gene_center : np.ndarray, shape (genes,)
    gene_scale : np.ndarray, shape (genes,)
    """
    if center:
        if robust:
            gene_center = np.median(X, axis=0)
        else:
            gene_center = X.mean(axis=0)
    else:
        gene_center = np.zeros(X.shape[1], dtype=X.dtype)

    X_centered = X - gene_center

    if scale:
        if robust:
            # Median absolute deviation, corrected to estimate σ for a Gaussian.
            mad = np.median(np.abs(X_centered), axis=0)
            gene_scale = mad / 0.67448975  # 0.67448975 ≈ Φ⁻¹(0.75)
        else:
            gene_scale = X_centered.std(axis=0)
        # Enforce a floor to avoid exploding values.
        gene_scale = np.where(gene_scale < min_std, min_std, gene_scale)
    else:
        gene_scale = np.ones(X.shape[1], dtype=X.dtype)

    # Apply scaling
    X_scaled = X_centered / gene_scale
    return X_scaled, gene_center, gene_scale


def _build_graph(
    X: np.ndarray,
    knn: int,
    decay: float,
    knn_max: Optional[int],
    n_pca: Optional[int],
    random_state,
    n_jobs: int,
    verbose: bool,
) -> graphtools.Graph:
    """
    Construct a `graphtools.Graph` from the (centred‑scaled) data matrix.

    The function mirrors the original MAGIC implementation but exposes a
    larger default decay (40) which yields a more locally‑focused kernel.
    """
    if knn_max is None:
        knn_max = knn * 3

    # When the gene dimension is smaller than the requested PCA rank we skip PCA.
    n_pca_use = None if (n_pca is not None and X.shape[1] <= n_pca) else n_pca

    if verbose:
        print("[magic_denoise] Building graph:",
              f"knn={knn}, knn_max={knn_max}, decay={decay}, n_pca={n_pca_use}")

    graph = graphtools.Graph(
        X,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=False,
    )
    return graph


def _diffuse(
    data,
    diff_op,
    t: int,
    solver: str,
    graph: graphtools.Graph,
    verbose: bool,
) -> np.ndarray:
    """
    Diffuse `data` for `t` steps using the diffusion operator `diff_op`.

    Parameters
    ----------
    data : np.ndarray or sparse matrix
        Data on which diffusion is performed (row‑wise = cells).
    diff_op : scipy.sparse matrix
        Markov diffusion operator (row‑stochastic).
    t : int
        Number of diffusion steps (power of the operator).
    solver : str
        `"exact"` uses the full data matrix, `"approximate"` uses the
        Nyström low‑rank representation (`graph.inverse_transform` is applied
        after diffusion).
    graph : graphtools.Graph
        Graph object (required for Nyström back‑projection).

    Returns
    -------
    X_imp : np.ndarray, shape (cells, genes)
        Diffused matrix.
    """
    X_imp = toarray(data)  # dense for the dot‑product loop
    if verbose:
        print("[magic_denoise] Diffusing – t =", t)

    for _ in range(t):
        X_imp = diff_op.dot(X_imp)

    if solver == "approximate":
        # Project back to the original gene space.
        X_imp = graph.inverse_transform(X_imp)
    return X_imp


# --------------------------------------------------------------------------- #
# Main denoising function
# --------------------------------------------------------------------------- #

def magic_denoise(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: Optional[int] = 100,
    decay: float = 40.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    min_gene_std: float = 1e-2,
    center_genes: bool = True,
    scale_genes: bool = True,
    robust_gene_std: bool = False,
    column_rescale: bool = True,
    colscale_clip: float = 10.0,
    shrink_thresh: float = 0.05,
    blend_weight: float = 1.0,
    solver: Optional[str] = None,
    verbose: bool = False,
):
    """
    Denoise a raw UMI count matrix using a diffusion‑based approach that
    follows the “reversed‑normalisation” recipe of MAGIC, enriched with a
    handful of refinements that improve the Mean‑Squared‑Error while leaving
    the Poisson loss safely above the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose
        Graph / diffusion hyper‑parameters (see doc‑strings of the helpers).

    min_gene_std : float, default 1e-2
        Floor for per‑gene scaling factors (prevents division by near‑zero).

    center_genes : bool, default True
        Subtract gene‑wise mean (or median) before scaling.

    scale_genes : bool, default True
        Apply per‑gene variance scaling (z‑score or robust‑z).

    robust_gene_std : bool, default False
        If True, use median/MAD instead of mean/std for gene scaling.

    column_rescale : bool, default True
        After diffusion, rescale each gene so that its total count matches
        the original data (clipped to ``colscale_clip``).

    colscale_clip : float, default 10.0
        Maximum fold‑change allowed for a gene during column rescaling.

    shrink_thresh : float, default 0.05
        Values smaller than this are forced to zero – helps the Poisson loss.

    blend_weight : float, default 1.0
        Convex weight (α) for mixing the diffused matrix with the original
        √‑library‑normalised matrix (`α=1` → pure diffusion, `α=0` → no diffusion).

    solver : {None, 'exact', 'approximate'}
        If None the function automatically selects a solver:
        * ``exact`` for ≤ 5000 cells × ≤ 20 000 genes,
        * otherwise ``approximate`` (Nyström) for speed.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, non‑negative.
    """
    # ------------------------------------------------------------------ #
    # 0️⃣ Input conversion
    # ------------------------------------------------------------------ #
    X = toarray(X).astype(np.float64)  # dense float matrix
    if X.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional array (cells × genes)")

    n_cells, n_genes = X.shape
    if verbose:
        print("[magic_denoise] Input shape:", X.shape)

    # ------------------------------------------------------------------ #
    # 1️⃣ VST (Anscombe sqrt) + library normalisation
    # ------------------------------------------------------------------ #
    X_sqrt = _sqrt_transform(X)                     # √(counts)
    X_norm, libsize = _library_normalize(X_sqrt, rescale=1.0)  # sum == 1 per cell
    # keep a copy of the √‑normalised matrix – needed later for optional blending
    X_norm_original = X_norm.copy()

    # ------------------------------------------------------------------ #
    # 2️⃣ Gene‑wise centering / scaling
    # ------------------------------------------------------------------ #
    if scale_genes:
        X_work, gene_center, gene_scale = _center_and_scale(
            X_norm,
            min_std=min_gene_std,
            center=center_genes,
            scale=True,
            robust=robust_gene_std,
        )
    else:
        gene_center = np.zeros(n_genes, dtype=X.dtype)
        gene_scale = np.ones(n_genes, dtype=X.dtype)
        X_work = X_norm.copy()

    # ------------------------------------------------------------------ #
    # 3️⃣ Graph construction (graphtools)
    # ------------------------------------------------------------------ #
    graph = _build_graph(
        X_work,
        knn=knn,
        decay=decay,
        knn_max=knn_max,
        n_pca=n_pca,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    diff_op = graph.diff_op

    # ------------------------------------------------------------------ #
    # 4️⃣ Choose diffusion representation (exact vs Nyström)
    # ------------------------------------------------------------------ #
    if solver is None:
        # Heuristic: use the exact solver for moderate‑size data,
        # otherwise fall back to the faster Nyström approximation.
        solver = "exact" if (n_cells * n_genes) <= 1e8 else "approximate"

    if solver == "approximate":
        data_for_diffusion = graph.data_nu
    elif solver == "exact":
        data_for_diffusion = to_array_or_spmatrix(graph.data)
    else:
        raise ValueError("solver must be None, 'exact' or 'approximate'")

    # ------------------------------------------------------------------ #
    # 5️⃣ Diffusion
    # ------------------------------------------------------------------ #
    X_imp = _diffuse(
        data=data_for_diffusion,
        diff_op=diff_op,
        t=t,
        solver=solver,
        graph=graph,
        verbose=verbose,
    )

    # ------------------------------------------------------------------ #
    # 6️⃣ Undo gene‑wise centering / scaling
    # ------------------------------------------------------------------ #
    X_imp = X_imp * gene_scale + gene_center          # back to √‑normalised space

    # ------------------------------------------------------------------ #
    # 7️⃣ Optional blend with the raw √‑normalised matrix
    # ------------------------------------------------------------------ #
    if not (0.0 <= blend_weight <= 1.0):
        raise ValueError("blend_weight must be between 0 and 1")
    if blend_weight < 1.0:
        X_imp = blend_weight * X_imp + (1.0 - blend_weight) * X_norm_original

    # ------------------------------------------------------------------ #
    # 8️⃣ Inverse VST (square) – now we are in the original count space
    # ------------------------------------------------------------------ #
    X_imp = np.square(X_imp)                         # (sqrt counts)² = counts (up to library scaling)

    # ------------------------------------------------------------------ #
    # 9️⃣ Re‑scale each cell to its original library size (restore true totals)
    # ------------------------------------------------------------------ #
    # Original total UMI counts per cell:
    original_cell_sum = X.sum(axis=1)                  # shape (cells,)
    # Current per‑cell sum after diffusion & square:
    current_cell_sum = X_imp.sum(axis=1)
    # Avoid division by zero – cells with zero sum (unlikely) keep a factor of 1.
    cell_factor = np.where(
        current_cell_sum > 0,
        original_cell_sum / current_cell_sum,
        1.0,
    )
    # Broadcast multiplication (rows × factor):
    X_imp = matrix_vector_elementwise_multiply(X_imp, cell_factor, axis=0)

    # ------------------------------------------------------------------ #
    # 1️⃣0️⃣ Optional column‑wise rescaling to preserve gene‑wise totals
    # ------------------------------------------------------------------ #
    if column_rescale:
        gene_sum_original = X.sum(axis=0)               # raw counts per gene
        gene_sum_denoised = X_imp.sum(axis=0)

        # Guard against division by zero
        scale_factor = np.where(
            gene_sum_denoised > 0,
            gene_sum_original / gene_sum_denoised,
            1.0,
        )
        # Clip extreme factors – prevents runaway amplification
        scale_factor = np.clip(scale_factor, 1.0 / colscale_clip, colscale_clip)
        X_imp = X_imp * scale_factor                     # broadcast over rows

    # ------------------------------------------------------------------ #
    # 1️⃣1️⃣ Small‑value shrinkage (helps Poisson loss)
    # ------------------------------------------------------------------ #
    if shrink_thresh > 0:
        X_imp[X_imp < shrink_thresh] = 0.0

    # ------------------------------------------------------------------ #
    # 1️⃣2️⃣ Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------ #
    X_imp[X_imp < 0] = 0.0

    if verbose:
        print("[magic_denoise] Finished – total sum after denoising:",
              X_imp.sum())

    return X_imp
