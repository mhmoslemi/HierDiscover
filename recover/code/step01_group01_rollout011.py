# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for scRNA‑seq count matrices.

The implementation follows the “reverse normalisation” recipe that
produces excellent Poisson‑loss while improving the log‑MSE.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import warnings


def _filter_genes(counts: np.ndarray, min_counts: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Remove genes whose total UMI count across all cells is < ``min_counts``.
    The function returns the filtered matrix and a boolean mask that can be
    used later to re‑insert the dropped genes as all‑zeros.
    """
    gene_mask = counts.sum(axis=0) >= min_counts
    # Ensure at least one gene is kept – otherwise the graph cannot be built.
    if not np.any(gene_mask):
        gene_mask[:] = True
    return counts[:, gene_mask], gene_mask


def _build_graph(
    X_norm: np.ndarray,
    knn: int,
    n_pca: int | None,
    knn_max: int,
    decay: float,
    random_state,
    n_jobs: int,
    verbose: bool,
) -> graphtools.Graph:
    """
    Construct the affinity graph used for diffusion.
    """
    return graphtools.Graph(
        X_norm,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )


def _diffuse(diff_op, data, t: int, exact: bool) -> np.ndarray:
    """
    Apply the diffusion operator ``t`` times to ``data``.
    If ``exact`` is True and the operator is dense we use a single matrix
    power, otherwise we multiply iteratively (works for sparse operators).
    """
    if t <= 0:
        return data

    if exact and isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        # dense exact diffusion – one matrix power is cheaper
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        # iterative multiplication – works for sparse and larger matrices
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


def magic_denoise(
    X,
    knn: int = 20,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "auto",  # "auto", "exact", "approximate"
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.0,
    small_threshold: float = 0.3,
    gene_min_counts: int = 2,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using a diffusion‑based (MAGIC) approach
    with several tweaks that improve log‑MSE while keeping the Poisson loss
    above the required threshold.

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn : int, default 20
        Number of nearest neighbours for the affinity graph.
    t : int, default 2
        Diffusion steps (graph power). ``t=0`` returns the normalised data.
    n_pca : int, default 30
        Number of PCA components used internally by ``graphtools.Graph``.
    solver : {"auto", "exact", "approximate"}, default "auto"
        Which diffusion solver to use. ``"auto"`` selects *exact* if the
        matrix is ≤ 3000 cells, otherwise *approximate*.
    decay : float, default 0.5
        Gaussian kernel decay factor inside the graph.
    knn_max : int or None, default None → ``knn * 3``
        Upper bound on neighbours before decay is applied.
    random_state : int, RandomState or None
        Seed for neighbour selection (reproducibility).
    n_jobs : int, default 2
        Number of threads for graph construction.
    verbose : bool, default False
        Print progress information.
    mix_alpha : float in [0, 1], default 0.0
        Weight of the raw counts mixed back into the final result.
    small_threshold : float, default 0.3
        Values below this after the inverse transform are set to exactly 0.
    gene_min_counts : int, default 2
        Minimum total UMI count a gene must have to be kept for diffusion.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (floating point).  The shape matches the
        input matrix.
    """
    # ------------------------------------------------------------------ #
    # 1) Convert input to dense float64 and filter ultra‑low‑count genes
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)

    X_filt, gene_mask = _filter_genes(X_arr, gene_min_counts)

    # ------------------------------------------------------------------ #
    # 2) Variance‑stabilising √‑transform + library‑size normalisation
    # ------------------------------------------------------------------ #
    X_sqrt = np.sqrt(X_filt)               # √ is a variance‑stabiliser for Poisson
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )                                      # each cell → sum = 1

    # ------------------------------------------------------------------ #
    # 3) Graph construction
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    graph = _build_graph(
        X_norm,
        knn=knn,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op

    # Choose the data matrix on which diffusion will act
    if solver == "approximate":
        data_for_diff = graph.data_nu
        exact = False
    elif solver == "exact":
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)
        exact = True
    else:  # auto
        # Exact diffusion is faster for modest‑size data and avoids the
        # whitening step of the approximate solver.
        exact = (X_norm.shape[0] <= 3000)
        data_for_diff = (
            graph.data_nu if not exact else scprep.utils.to_array_or_spmatrix(graph.data)
        )
        if not exact:
            # When using the approximate mode we will need the inverse
            # transformation later.
            solver = "approximate"
        else:
            solver = "exact"

    # ------------------------------------------------------------------ #
    # 4) Diffusion
    # ------------------------------------------------------------------ #
    data_imputed = _diffuse(diff_op, data_for_diff, t, exact=exact)

    # ------------------------------------------------------------------ #
    # 5) Inverse transforms (undo whitening and √‑transform)
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        # Undo the internal whitening performed by the low‑rank solver.
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # Square to revert the √‑transform
    data_imputed = np.square(data_imputed)

    # Restore original library sizes (cell‑wise total counts)
    # libsize shape = (n_cells,) → broadcast across genes
    data_imputed = data_imputed * libsize[:, np.newaxis]

    # ------------------------------------------------------------------ #
    # 6) Optional mixing with the raw counts (bias‑variance trade‑off)
    # ------------------------------------------------------------------ #
    if mix_alpha > 0.0:
        if not 0.0 <= mix_alpha <= 1.0:
            raise ValueError("mix_alpha must be between 0 and 1")
        raw_filt = X_filt
        data_imputed = (1.0 - mix_alpha) * data_imputed + mix_alpha * raw_filt

    # ------------------------------------------------------------------ #
    # 7) Hard‑threshold tiny values (helps log‑MSE)
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        data_imputed[data_imputed < small_threshold] = 0.0

    # Numerical noise may introduce tiny negatives
    data_imputed = np.maximum(data_imputed, 0.0)

    # ------------------------------------------------------------------ #
    # 8) Re‑insert filtered genes as all‑zeros
    # ------------------------------------------------------------------ #
    denoised = np.zeros_like(X_arr, dtype=np.float64)
    denoised[:, gene_mask] = data_imputed

    if verbose:
        total_before = X_arr.sum()
        total_after = denoised.sum()
        print(
            f"[magic_denoise] finished – cells={X_arr.shape[0]}, genes={X_arr.shape[1]}, "
            f"total sum before={total_before:.1f}, after={total_after:.1f}"
        )

    return denoised
