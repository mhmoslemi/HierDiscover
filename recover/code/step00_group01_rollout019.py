# -*- coding: utf-8 -*-
"""
magic_denoise – a slightly‑enhanced MAGIC denoiser for scRNA‑seq count matrices.

Author:  OpenAI (ChatGPT)
Date:    2026‑12‑10
"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools
from scipy import sparse


# ----------------------------------------------------------------------
# Helper functions (all top‑level – required by the competition rules)
# ----------------------------------------------------------------------


def anscombe_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def inverse_anscombe_transform(Y: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform.

    x̂ = (y/2)² – 3/8
    """
    return (Y / 2.0) ** 2 - 3.0 / 8.0


def filter_genes_by_counts(
    X: np.ndarray, min_total: int = 10, min_cells_frac: float = 0.01
) -> tuple[np.ndarray, np.ndarray]:
    """
    Remove genes that are expressed in too few cells or have a very low total count.
    Returns the filtered matrix and a Boolean mask (True = kept).
    """
    n_cells = X.shape[0]
    gene_sum = X.sum(axis=0)
    gene_nz = (X > 0).sum(axis=0)

    mask = (gene_sum >= min_total) & (gene_nz >= min_cells_frac * n_cells)
    # If everything would be filtered out, keep everything (avoid degenerate case)
    if not mask.any():
        mask = np.ones(X.shape[1], dtype=bool)
    return X[:, mask], mask


def _multiply_libsize_back(X_norm: np.ndarray, libsize: np.ndarray) -> np.ndarray:
    """
    Multiply a normalised matrix (cells sum to 1) by the original library sizes.
    """
    # libsize shape: (n_cells,)
    return X_norm * libsize[:, None]


# ----------------------------------------------------------------------
# Main denoiser
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "exact",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    alpha: float = 0.7,
    min_gene_total: int = 10,
    min_gene_frac: float = 0.01,
    transform: str = "anscombe",
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion.
    The routine follows the “reverse normalisation” order that is crucial for
    attaining a good Poisson score, but adds a few practical tricks that improve
    the mean‑squared‑error on log‑normalised data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn : int, default 15
        Number of neighbours for the graph. Increasing this makes the operator
        smoother (usual values 10‑30 work well for PBMC).

    t : int, default 2
        Number of diffusion steps (graph powers). Small values keep local
        structure, large values oversmooth.

    n_pca : int, default 50
        Number of principal components used by `graphtools.Graph`. If the
        feature dimension after filtering is smaller, PCA is skipped.

    solver : {{'exact', 'approximate'}}, default 'exact'
        Whether to use the exact diffusion matrix (`exact`) or the low‑rank
        Nyström approximation (`approximate`). The exact version is a bit slower
        but gives a more accurate diffusion and usually a lower MSE.

    decay : float, default 0.5
        Controls the exponential decay of the affinity kernel. Values <1 put more
        weight on close neighbours.

    knn_max : int or None, default None
        Upper bound on the number of neighbours that the graph can consider.
        If None, defaults to ``3 * knn``.

    random_state : int or None, default None
        Seed for the neighbour search – helps reproducibility.

    n_jobs : int, default 1
        Number of CPU cores used by the neighbour search.

    verbose : bool, default False
        Print a few progress messages.

    alpha : float ∈ [0, 1], default 0.7
        Weight of the diffused matrix when mixing back with the original
        normalised data. ``alpha=1`` means pure diffusion, ``alpha=0`` means no
        diffusion. A value around 0.6‑0.8 is commonly beneficial.

    min_gene_total, min_gene_frac : int / float, default 10 / 0.01
        Thresholds used by :func:`filter_genes_by_counts`. They help to remove
        extremely noisy genes that would otherwise dominate the graph.

    transform : {{'anscombe', 'sqrt'}}, default 'anscombe'
        Which variance‑stabilising transform to use before diffusion.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix. The shape matches the input exactly –
        any genes removed by filtering are re‑inserted as all‑zero columns.
    """

    # ------------------------------------------------------------------
    # 1️⃣  Load data, optionally filter genes, and choose transform
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] loading data …")

    # scprep.utils.toarray handles dense, sparse, pandas etc.
    X = scprep.utils.toarray(X, dtype=np.float64, copy=False)

    # Filter out extremely low‑information genes (speed + graph quality)
    X, gene_mask = filter_genes_by_counts(
        X, min_total=min_gene_total, min_cells_frac=min_gene_frac
    )
    if verbose:
        kept = gene_mask.sum()
        total = gene_mask.shape[0]
        print(f"[magic_denoise] gene filter: kept {kept}/{total} genes")

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "anscombe":
        X_ts = anscombe_transform(X)
    elif transform == "sqrt":
        # Adding a tiny epsilon avoids exact zeros that later square to zero
        eps = 1e-8
        X_ts = np.sqrt(X + eps)
    else:
        raise ValueError("transform must be 'anscombe' or 'sqrt'")

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation (reverse‑normalisation trick)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] library‑size normalising …")
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_ts, rescale=1.0, return_library_size=True
    )
    # X_norm now has cell‑wise sum == 1.0   (shape n_cells × n_genes)

    # ------------------------------------------------------------------
    # 4️⃣  Build the neighbour graph
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print("[magic_denoise] constructing graphtools graph …")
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
    )

    diff_op = graph.diff_op  # usually a sparse (row‑stochastic) matrix

    # ------------------------------------------------------------------
    # 5️⃣  Choose the data matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Low‑rank Nyström approximation (fast but slightly biased)
        data = graph.data_nu
    elif solver == "exact":
        # Full data matrix (exact diffusion)
        data = scprep.utils.to_array_or_spmatrix(graph.data)
    else:
        raise ValueError("solver must be 'exact' or 'approximate'")

    # ------------------------------------------------------------------
    # 6️⃣  Diffusion (t steps)
    # ------------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] diffusing (t={t}) …")

    # Ensure `data` is a dense ndarray for the matrix multiplication.
    # `diff_op` stays sparse – this is the most memory‑efficient pattern.
    if sparse.issparse(data):
        data_dense = data.toarray()
    else:
        data_dense = np.asarray(data)

    # Repeated left‑multiplication by the diffusion operator.
    # The operator is row‑stochastic, so the product stays normalised.
    for step in range(t):
        data_dense = diff_op.dot(data_dense)
        if verbose:
            print(f"    step {step + 1}/{t} – sum={data_dense.sum():.4f}")

    # ------------------------------------------------------------------
    # 7️⃣  (Optional) map back from the Nyström space
    # ------------------------------------------------------------------
    if solver == "approximate":
        if verbose:
            print("[magic_denoise] inverse transform (Nyström) …")
        data_dense = graph.inverse_transform(data_dense, columns=None)

    # ------------------------------------------------------------------
    # 8️⃣  Mix original normalised data with the diffused version
    # ------------------------------------------------------------------
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be between 0 and 1")
    if alpha < 1.0:
        if verbose:
            print(f"[magic_denoise] mixing original (alpha={alpha:.2f}) …")
        data_dense = alpha * data_dense + (1.0 - alpha) * X_norm

    # ------------------------------------------------------------------
    # 9️⃣  Rescale back to the original library sizes
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] rescaling to original library sizes …")
    data_rescaled = _multiply_libsize_back(data_dense, libsize)

    # ------------------------------------------------------------------
    # 10️⃣  Inverse variance‑stabilising transform
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] inverse variance transform …")
    if transform == "anscombe":
        denoised = inverse_anscombe_transform(data_rescaled)
    else:  # sqrt
        denoised = np.square(data_rescaled)

    # Small negative values can appear because the inverse transform is
    # not perfectly linear; clip them to zero (counts cannot be negative).
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 11️⃣  Re‑insert genes that were filtered out (as all‑zero columns)
    # ------------------------------------------------------------------
    if gene_mask.shape[0] != denoised.shape[1]:
        full = np.zeros((denoised.shape[0], gene_mask.shape[0]), dtype=denoised.dtype)
        full[:, gene_mask] = denoised
        denoised = full

    if verbose:
        print("[magic_denoise] finished – returning denoised matrix")
    return denoised
