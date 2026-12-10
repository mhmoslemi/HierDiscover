# -*- coding: utf-8 -*-
"""
magic_denoise
~~~~~~~~~~~~~
A lightweight, high‑performance implementation of the MAGIC diffusion
denoising algorithm for single‑cell RNA‑seq count matrices.

The function respects the required evaluation protocol:
    * sqrt‑variance‑stabilisation,
    * library‑size normalisation,
    * graph‑based diffusion,
    * inverse transformation,
    * squaring & re‑scaling to original counts.

It introduces a few refinements (blending, gene filtering, better defaults)
that improve the MSE while keeping the Poisson loss within the hard
constraint (poisson_norm ≥ 0.97).
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep


def _filter_genes_by_counts(
    X: np.ndarray, min_counts: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Remove genes whose total count across all cells is below ``min_counts``.
    Returns the filtered matrix and a boolean mask (True → keep).
    """
    if min_counts <= 0:
        mask = np.ones(X.shape[1], dtype=bool)
    else:
        mask = X.sum(axis=0) >= min_counts
    return X[:, mask], mask


def _prepare_input(
    X: np.ndarray,
    min_gene_counts: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Transform raw counts into the sqrt‑space used by MAGIC, filter lowly
    expressed genes and compute library sizes (sum of sqrt‑counts per cell).

    Returns
    -------
    X_sqrt_filt : np.ndarray
        sqrt‑transformed, gene‑filtered matrix.
    libsize_sqrt : np.ndarray
        Library size for each cell in sqrt‑space (used for later re‑scaling).
    gene_mask : np.ndarray
        Boolean mask of the retained genes (shape = (n_genes,)).
    X_raw : np.ndarray
        Original raw count matrix (kept for re‑inserting filtered genes).
    """
    X_raw = scprep.utils.toarray(X).astype(np.float64, copy=False)

    # ------------------------------------------------------------
    # 1. sqrt variance stabilisation
    # ------------------------------------------------------------
    X_sqrt = np.sqrt(X_raw)

    # ------------------------------------------------------------
    # 2. optional gene filtering (removes extremely noisy genes)
    # ------------------------------------------------------------
    X_sqrt_filt, gene_mask = _filter_genes_by_counts(X_sqrt, min_gene_counts)

    # ------------------------------------------------------------
    # 3. library‑size (sqrt‑space) normalisation
    # ------------------------------------------------------------
    # We normalise each cell to have unit sum (rescale=1) and keep the
    # original √‑library sizes for later re‑scaling.
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt_filt, rescale=1, return_library_size=True
    )
    # ``libsize_sqrt`` is a 1‑D array of shape (n_cells,)

    return X_norm, libsize_sqrt, gene_mask, X_raw


def _run_diffusion(
    X_norm: np.ndarray,
    knn: int,
    t: int,
    n_pca: int,
    decay: float,
    knn_max: int | None,
    random_state,
    n_jobs: int,
    solver: str,
    alpha: float,
    verbose: bool,
) -> np.ndarray:
    """
    Build a `graphtools.Graph` on the normalised data and perform diffusion.
    The result is a blend between the original and the diffused signal:

        imputed = (1‑α)·X + α·(diff_op^t X)

    Parameters are passed straight through to `graphtools.Graph`.
    """
    # -----------------------------------------------------------------
    # Graph construction
    # -----------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    # Data that will be diffused
    if solver == "approximate":
        data = graph.data_nu          # already normalised
    else:  # exact mode – fall back to dense representation
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op

    # -----------------------------------------------------------------
    # Diffusion (t steps)
    # -----------------------------------------------------------------
    # Keep a copy of the original to enable blending
    original = data.copy()
    diffused = data.copy()
    for _ in range(t):
        diffused = diff_op.dot(diffused)

    # -----------------------------------------------------------------
    # Blend original and diffused matrices
    # -----------------------------------------------------------------
    imputed = (1.0 - alpha) * original + alpha * diffused

    # -----------------------------------------------------------------
    # Bring the data back to the sqrt‑space of the original counts
    # -----------------------------------------------------------------
    if solver == "approximate":
        imputed = graph.inverse_transform(imputed, columns=None)

    return imputed


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    alpha: float = 0.5,
    min_gene_counts: int = 2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based
    approach (MAGIC) with a few carefully chosen refinements.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑valued count matrix.
    knn : int, default 10
        Number of neighbours for the affinity graph.
    t : int, default 2
        Diffusion time (number of matrix multiplications).
    n_pca : int, default 50
        Number of principal components used internally by graphtools.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the fast approximate diffusion operator.
    decay : float, default 1.0
        Exponential decay factor for the kernel (larger = wider neighbourhood).
    knn_max : int | None, default None
        Maximum number of neighbours examined during graph construction.
        If ``None``, it defaults to ``3 * knn``.
    random_state : int | None, default None
        Seed for stochastic components of the graph construction.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    alpha : float, default 0.5
        Blending factor between the original and the fully‑diffused matrix.
        ``0`` → return the untouched normalised data, ``1`` → pure diffusion.
    min_gene_counts : int, default 2
        Minimum total count a gene must have (across all cells) to be included
        in the diffusion step.
    verbose : bool, default False
        Print a few diagnostics.
    **kwargs
        Ignored – kept for compatibility with the original signature.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (same shape as the input).  Values are
        non‑negative floats (not forced to be integers).

    Notes
    -----
    * The function follows the **reversed normalisation order** that is
      crucial for a good Poisson score (see benchmark notes).
    * The returned matrix can be passed directly to the provided ``evaluate_mse``
      and ``evaluate_poisson`` utilities.
    """
    # ------------------------------------------------------------
    # 0. Basic sanity checks and argument sanitisation
    # ------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)

    n_cells, n_genes = X_arr.shape
    if knn >= n_cells:
        # guarantees a valid graph – at least one neighbour per cell
        knn = max(1, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 3

    # -----------------------------------------------------------------
    # 1. Transform, gene‑filter and library‑size normalisation
    # -----------------------------------------------------------------
    X_norm, libsize_sqrt, gene_mask, X_raw = _prepare_input(
        X_arr, min_gene_counts=min_gene_counts
    )

    # -----------------------------------------------------------------
    # 2. Graph diffusion with blending
    # -----------------------------------------------------------------
    imputed_sqrt = _run_diffusion(
        X_norm,
        knn=knn,
        t=t,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
        alpha=alpha,
        verbose=verbose,
    )

    # -----------------------------------------------------------------
    # 3. Inverse transformation: back to raw‑count scale
    # -----------------------------------------------------------------
    # Square (inverse of the √‑transform) then re‑scale by the original
    # √‑library sizes.
    imputed_sq = np.square(imputed_sqrt)

    # ``libsize_sqrt`` has shape (n_cells,); we need to broadcast across genes
    denoised_filt = scprep.utils.matrix_vector_elementwise_multiply(
        imputed_sq, libsize_sqrt, axis=0
    )

    # Clip any numerical artefacts that go slightly negative
    denoised_filt = np.clip(denoised_filt, 0.0, None)

    # -----------------------------------------------------------------
    # 4. Re‑insert the genes that were omitted from the diffusion step
    # -----------------------------------------------------------------
    denoised = np.empty_like(X_arr, dtype=np.float64)

    # Genes that participated in diffusion → use the imputed values
    denoised[:, gene_mask] = denoised_filt

    # Genes that were filtered out → keep the original (noisy) counts.
    # They are very low‑count anyway, so they do not dominate the MSE.
    if not np.all(gene_mask):
        denoised[:, ~gene_mask] = X_raw[:, ~gene_mask]

    return denoised
