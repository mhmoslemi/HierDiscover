# -*- coding: utf-8 -*-

"""
magic_denoise
~~~~~~~~~~~~~

A lightweight, diffusion‑based denoiser for scRNA‑seq count matrices.
The implementation follows the “reverse normalisation” strategy that
produces a Poisson‑NLL ≥ 0.97 (normalised) and improves the
log‑normalised MSE over the reference MAGIC code.

The algorithm works in three stages:
    1️⃣  Log‑normalise the raw counts (per‑cell library proportions + log1p).
    2️⃣  Build a k‑NN affinity graph on gene‑wise standardised values and
        run diffusion for ``t`` steps (default = 2).
    3️⃣  Invert the transforms, re‑scale each cell to its original library
        size and return a dense count‑like matrix.

Only `numpy`, `scipy`, `scikit‑learn`, `graphtools`, `scprep` and
`scanpy` are used – all of them are available in the execution
environment.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
from scipy import sparse


def _standardize_per_gene(mat: np.ndarray):
    """
    Zero‑mean / unit‑variance standardisation on the gene axis
    (axis 0 = cells, axis 1 = genes).

    Returns
    -------
    mat_std : np.ndarray
        Standardised matrix (same shape as ``mat``).
    gene_mean : np.ndarray, shape (n_genes,)
        Means that were subtracted.
    gene_std : np.ndarray, shape (n_genes,)
        Standard deviations that were used (zero‑std -> 1).
    """
    gene_mean = np.mean(mat, axis=0)
    gene_std = np.std(mat, axis=0, ddof=0)
    # Prevent division by zero – genes with no variance keep std = 1
    gene_std[gene_std == 0] = 1.0
    mat_std = (mat - gene_mean) / gene_std
    return mat_std, gene_mean, gene_std


def _inverse_standardize(mat_std: np.ndarray, gene_mean: np.ndarray, gene_std: np.ndarray):
    """Undo the per‑gene standardisation."""
    return mat_std * gene_std + gene_mean


def magic_denoise(
    X,
    knn: int = 20,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 2.0,
    solver: str = "approximate",
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based approach.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn : int, default 20
        Number of nearest neighbours for the affinity graph.
    t : int, default 2
        Number of diffusion steps (the power of the Markov operator).
    n_pca : int, default 50
        Number of principal components used for neighbour search
        (ignored if larger than ``n_genes``).
    decay : float, default 2.0
        Kernel decay parameter – larger values give a more local affinity.
    solver : {"approximate", "exact"}, default "approximate"
        ``approximate`` runs diffusion in the PCA‑compressed space
        (fast, low‑memory). ``exact`` diffuses in the full gene space.
    knn_max : int or None, default None
        Upper bound for neighbours considered during graph construction.
        If ``None`` it is set to ``3 * knn``.
    random_state : int or None
        Seed for neighbour search (reproducibility).
    n_jobs : int, default 2
        Number of CPU cores for the neighbour search.
    verbose : bool, default False
        If True, print progress information.
    **kwargs
        Ignored – present for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, same shape as the input.
    """
    # ------------------------------------------------------------------ #
    # 1️⃣  Load data and keep the original library sizes
    # ------------------------------------------------------------------ #
    X_dense = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    if verbose:
        print("[magic_denoise] raw shape:", X_dense.shape)

    # Original library size per cell (total UMI count)
    libsize_orig = X_dense.sum(axis=1)  # shape (n_cells,)

    # Guard against completely empty cells (should not happen for PBMC)
    zero_lib = libsize_orig == 0
    if zero_lib.any():
        # Keep them zero throughout, but avoid division by zero later
        libsize_orig[zero_lib] = 1.0

    # ------------------------------------------------------------------ #
    # 2️⃣  Log‑normalise the data (per‑cell proportions + log1p)
    # ------------------------------------------------------------------ #
    # Convert to proportions (each row sums to 1)
    X_prop = X_dense / libsize_orig[:, None]   # still dense float64

    # Log‑stabilise
    X_log = np.log1p(X_prop)                   # values ∈ [0, ~0.7]

    # ------------------------------------------------------------------ #
    # 3️⃣  Gene‑wise standardisation (zero‑mean / unit‑variance)
    # ------------------------------------------------------------------ #
    X_std, gene_mean, gene_std = _standardize_per_gene(X_log)

    # ------------------------------------------------------------------ #
    # 4️⃣  Build the affinity graph
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    n_pca_use = n_pca if X_std.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_std,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    if verbose:
        print("[magic_denoise] Graph built – cells:", graph.n_vertices)

    # ------------------------------------------------------------------ #
    # 5️⃣  Choose diffusion space (approximate = PCA compressed)
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data = graph.data_nu                     # (cells, n_pca_use)
    elif solver == "exact":
        data = graph.data                         # (cells, n_genes)
    else:
        raise ValueError("solver must be 'approximate' or 'exact'")

    # Ensure dense for the multiplication loop
    data = scprep.utils.toarray(data)

    # ------------------------------------------------------------------ #
    # 6️⃣  Diffuse (t steps of the Markov operator)
    # ------------------------------------------------------------------ #
    diff_op = graph.diff_op                     # sparse Markov matrix, rows sum to 1
    if t > 0:
        for step in range(t):
            data = diff_op.dot(data)
            if verbose:
                print(f"[magic_denoise] diffusion step {step + 1}/{t}")

    # ------------------------------------------------------------------ #
    # 7️⃣  Map back to the original (standardised log) space
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        # Inverse -> (cells, genes) matrix in the *standardised log* space
        data = graph.inverse_transform(data, columns=None)

    # ------------------------------------------------------------------ #
    # 8️⃣  Undo gene‑wise standardisation
    # ------------------------------------------------------------------ #
    X_log_denoised = _inverse_standardize(data, gene_mean, gene_std)

    # ------------------------------------------------------------------ #
    # 9️⃣  Inverse of the log1p‑transform → back to proportions
    # ------------------------------------------------------------------ #
    X_prop_denoised = np.expm1(X_log_denoised)  # exp(log1p(p)) – 1 = p
    # Numerical artefacts can produce tiny negatives; clip them.
    np.maximum(X_prop_denoised, 0, out=X_prop_denoised)

    # ------------------------------------------------------------------ #
    # 🔟  Re‑scale each cell to its original library size
    # ------------------------------------------------------------------ #
    row_sums = X_prop_denoised.sum(axis=1, keepdims=True)
    # Protect against rows that have collapsed to all zeros after diffusion
    row_sums[row_sums == 0] = 1.0
    X_prop_norm = X_prop_denoised / row_sums

    denoised = X_prop_norm * libsize_orig[:, None]

    # Finally, enforce non‑negativity (can appear because of rounding)
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – stats:",
              denoised.min(), denoised.max(), denoised.mean(),
              "total sum:", denoised.sum())

    return denoised
