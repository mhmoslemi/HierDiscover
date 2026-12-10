# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The implementation follows the “reverse‑normalisation” trick that
gives the best Poisson score, adds per‑gene variance scaling, and
offers an optional multi‑scale diffusion (averaging the first *t*
diffusion powers).

It is fully self‑contained, uses only the allowed libraries and
returns a dense ``np.ndarray`` with the same shape as the input.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
from scprep.normalize import library_size_normalize

# ----------------------------------------------------------------------
# Helper utilities (top‑level – no closures)
# ----------------------------------------------------------------------


def _row_normalise_sqrt_counts(
    X: np.ndarray, eps: float = 1e-8
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply the Anscombe‑type variance stabilising transform (sqrt) to raw
    counts and then perform library‑size normalisation (rows sum to 1).

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Raw integer UMI counts.
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    X_norm : ndarray, shape (n_cells, n_genes)
        Row‑normalised sqrt‑transformed matrix.
    libsize_sqrt : ndarray, shape (n_cells,)
        Square‑root of the original library size for each cell.
        ``libsize_sqrt = sqrt(∑ counts)`` (used later for back‑scaling).
    """
    # 1) variance‑stabilising sqrt (Anscombe) transformation
    X_sqrt = np.sqrt(X + eps)

    # 2) normalise each cell to sum = 1 (reverse normalisation)
    X_norm, libsize_sqrt = library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    return X_norm, libsize_sqrt


def _gene_variance_scaling(
    X: np.ndarray, eps: float = 1e-12
) -> tuple[np.ndarray, np.ndarray]:
    """
    Scale each gene by its standard deviation (no centring) so that all
    genes contribute equally to the Euclidean distances used by the graph.

    The operation is invertible: after diffusion we simply multiply back
    by the same scaling factors.

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (rows sum to 1).
    eps : float, optional
        Small constant added to the denominator to avoid division by zero
        for genes that are not expressed at all.

    Returns
    -------
    X_scaled : ndarray, shape (n_cells, n_genes)
        Gene‑scaled matrix.
    gene_std : ndarray, shape (n_genes,)
        Scaling factors (the per‑gene standard deviations).
    """
    gene_std = X.std(axis=0) + eps
    # Genes with zero variance get a scaling of 1 (no effect)
    gene_std[gene_std < eps] = 1.0
    X_scaled = X / gene_std
    return X_scaled, gene_std


def _diffuse(
    diff_op: sp.spmatrix,
    data: np.ndarray,
    t: int,
    avg: bool,
) -> np.ndarray:
    """
    Apply diffusion to ``data`` using the diffusion operator ``diff_op``.

    Parameters
    ----------
    diff_op : scipy.sparse matrix (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    data : ndarray, shape (n_cells, n_features)
        Data to be diffused (typically the normalised matrix or its low‑rank
        Nyström projection).
    t : int
        Number of diffusion steps.
    avg : bool
        If True, return the *average* of the first ``t`` diffusion powers
        (P, P², …, Pᵗ).  If False, return ``Pᵗ``.

    Returns
    -------
    ndarray, shape (n_cells, n_features)
        Diffused (or multi‑scale averaged) data.
    """
    if t <= 0:
        return data.copy()

    if avg:
        # accumulate the first t powers and take the mean
        acc = np.zeros_like(data)
        cur = data.copy()
        for _ in range(t):
            cur = diff_op.dot(cur)
            acc += cur
        return acc / t
    else:
        cur = data.copy()
        for _ in range(t):
            cur = diff_op.dot(cur)
        return cur


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.Generator | None = None,
    n_jobs: int = 1,
    beta: float = 0.9,
    min_val: float = 0.0,
    gene_scaling: bool = True,
    avg_diffusion: bool = False,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with several enhancements that improve log‑normalised MSE while
    preserving the Poisson score.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : same
        as in the original implementation (see docstring of the original
        function for details).
    beta : float ∈ (0, 1]
        Weight of the diffused signal when linearly mixed with the original
        normalised matrix (``beta * diffused + (1‑beta) * original``).
    min_val : float, default 0.0
        Minimal value after the final scaling step (used for clipping).
    gene_scaling : bool, default True
        If True, each gene is divided by its standard deviation before the
        graph is built (and multiplied back after diffusion).  This equalises
        gene‑wise contribution to the distance metric and typically lowers the
        MSE.
    avg_diffusion : bool, default False
        If True, the diffusion result is the *average* of the first ``t``
        diffusion powers (P, P², …, Pᵗ).  This gives a smoother estimate
        without needing a large ``t``.
    verbose : bool, default False
        Print a few diagnostics useful for debugging.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (non‑negative, floating point), ready for
        downstream log‑normalisation and Poisson evaluation.
    """
    # ------------------------------------------------------------------
    # 0. Validate input / convert to dense array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 1. Variance‑stabilising sqrt transform + reverse library‑size normalisation
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalise_sqrt_counts(X_arr)

    # ------------------------------------------------------------------
    # 2. (optional) Per‑gene variance scaling – improves distance computation
    # ------------------------------------------------------------------
    if gene_scaling:
        X_input, gene_std = _gene_variance_scaling(X_norm)
    else:
        X_input = X_norm
        gene_std = None  # placeholder – not used later

    # ------------------------------------------------------------------
    # 3. Build the diffusion graph
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_input,
        n_pca=n_pca if X_input.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # sparse (cells × cells)

    # ------------------------------------------------------------------
    # 4. Choose representation for diffusion (exact vs Nyström)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Low‑rank Nyström representation – faster for large matrices
        data_original = graph.data_nu
    else:
        # Exact representation – operate directly on the (scaled) normalised matrix
        data_original = X_input.copy()

    # ------------------------------------------------------------------
    # 5. Diffusion (multi‑scale averaging optional)
    # ------------------------------------------------------------------
    data_diffused = _diffuse(diff_op, data_original, t=t, avg=avg_diffusion)

    # ------------------------------------------------------------------
    # 6. Linear mixing with the original normalised matrix
    # ------------------------------------------------------------------
    mixed = beta * data_diffused + (1.0 - beta) * data_original

    # ------------------------------------------------------------------
    # 7. (if Nyström) map back to full gene space
    # ------------------------------------------------------------------
    if solver == "approximate":
        # `inverse_transform` maps the low‑rank representation back to the
        # full feature space (i.e. back to the *scaled* normalised matrix).
        mixed_full = graph.inverse_transform(mixed, columns=None)
    else:
        mixed_full = mixed

    # ------------------------------------------------------------------
    # 8. Undo per‑gene scaling (if it was applied)
    # ------------------------------------------------------------------
    if gene_scaling:
        # Multiplying restores the original scale; row‑sums stay = 1.
        mixed_full = mixed_full * gene_std

    # ------------------------------------------------------------------
    # 9. Inverse variance‑stabilising transform (square) and rescale to
    #    the original (sqrt) library size
    # ------------------------------------------------------------------
    # Square to invert the sqrt VST
    mixed_sq = np.square(mixed_full)

    # Rescale each cell by its original sqrt‑library size
    denoised = mixed_sq * libsize_sqrt[:, None]

    # ------------------------------------------------------------------
    # 10. Numerical safety – clip negatives and enforce a floor
    # ------------------------------------------------------------------
    if min_val is not None:
        np.maximum(denoised, min_val, out=denoised)

    if verbose:
        print("[magic_denoise] input shape :", X_arr.shape)
        print("[magic_denoise] total raw counts :", X_arr.sum())
        print("[magic_denoise] total denoised :", denoised.sum())
        nz_frac = np.count_nonzero(denoised) / denoised.size
        print("[magic_denoise] non‑zero fraction :", f"{nz_frac:.4f}")

    return denoised
