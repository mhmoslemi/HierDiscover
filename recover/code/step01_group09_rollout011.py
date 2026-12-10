# -*- coding: utf-8 -*-
"""
magic_denoise
============

A small but effective rewrite of the original MAGIC implementation that
* (i)  works on the raw (Anscombe‑stabilised) counts **before** any
       library‑size normalisation (the “reversed‑normalisation” trick);
* (ii) rescales each cell back to its original library size **after** diffusion;
* (iii) adds a lightweight gene‑wise variance scaling;
* (iv) blends the smoothed matrix with the raw counts to avoid over‑smoothing;
* (v) keeps the whole pipeline inside the ~400 s / 2‑CPU budget.

The function follows the exact signature required by the evaluation
framework.

"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
from scprep.utils import toarray, to_array_or_spmatrix


def _anscombe_transform(X: np.ndarray, eps: float = 3.0 / 8.0) -> np.ndarray:
    """Anscombe variance stabilising transform for Poisson data.

    Parameters
    ----------
    X : np.ndarray
        Raw count matrix (non‑negative).
    eps : float, optional (default 3/8)
        Small constant that makes the transform unbiased for low counts.

    Returns
    -------
    np.ndarray
        ``sqrt(X + eps)`` – still non‑negative.
    """
    return np.sqrt(X + eps)


def _inverse_anscombe(Y: np.ndarray, eps: float = 3.0 / 8.0) -> np.ndarray:
    """Inverse of the Anscombe transform (approximate).

    The exact inverse is a series, but ``Y**2 - eps`` works well for the
    range of counts typically encountered in scRNA‑seq.
    """
    out = Y * Y - eps
    out[out < 0] = 0.0
    return out


def _gene_scale(X: np.ndarray, min_std: float = 1e-2) -> tuple[np.ndarray, np.ndarray]:
    """Scale each gene (column) to unit variance.

    Returns the scaled matrix and the vector of scaling factors (the original
    standard deviations, with a floor at ``min_std``).
    """
    gene_std = X.std(axis=0)
    gene_std = np.where(gene_std < min_std, min_std, gene_std)
    X_scaled = X / gene_std
    return X_scaled, gene_std


def _cell_size_rescale(
    X: np.ndarray,
    target_libsize: np.ndarray,
) -> np.ndarray:
    """Rescale every cell so that its total UMI count matches ``target_libsize``.

    Parameters
    ----------
    X : np.ndarray
        Matrix to be rescaled (cells × genes, all non‑negative).
    target_libsize : np.ndarray, shape (n_cells,)
        Desired total count per cell (normally the original library size).

    Returns
    -------
    np.ndarray
        Rescaled matrix.
    """
    # current library size per cell (might be zero – protect against div‑by‑0)
    current = X.sum(axis=1)
    # avoid division by zero; if a cell has sum==0 we keep it zero
    factor = np.divide(
        target_libsize, current, out=np.zeros_like(target_libsize), where=current != 0
    )
    # broadcast the factor over the genes dimension
    return X * factor[:, None]


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 2,
    n_pca: int | None = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    scale_genes: bool = True,
    min_gene_std: float = 1e-2,
    blend_alpha: float = 0.85,
    anscombe: bool = True,
):
    """
    Denoise a raw UMI count matrix (cells × genes) with a diffusion‑based
    approach that respects the “reversed‑normalisation” recipe proven to
    give excellent Poisson loss while also improving MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, default 15
        Number of neighbours for the affinity graph.
    t : int, default 2
        Diffusion time (how many times the Markov operator is applied).
    n_pca : int or None, default 50
        Dimensionality of the PCA that precedes graph construction.
        If ``None`` the raw high‑dimensional matrix is used.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the Nyström low‑rank approximation (fast) or the
        exact diffusion matrix.
    decay : float, default 1.0
        Exponent for the distance‑decay kernel.
    knn_max : int or None
        Upper bound on the number of neighbours examined when constructing
        the graph.  ``None`` → ``knn*3``.
    random_state : int, RandomState or None
        Seed for stochastic parts of the graph construction.
    n_jobs : int, default 2
        Number of threads for graph construction.
    verbose : bool, default False
        Print diagnostic information.
    scale_genes : bool, default True
        Whether to variance‑scale genes (z‑score‑like) after the VST.
    min_gene_std : float, default 1e‑2
        Floor for per‑gene standard deviation when scaling.
    blend_alpha : float, default 0.85
        Weight of the diffusion‑imputed matrix in the final convex blend.
        ``1‑blend_alpha`` weight is given to the raw counts – this protects
        against over‑smoothing for low‑expressed genes.
    anscombe : bool, default True
        Use the Anscombe VST (sqrt(x+3/8)) instead of a plain sqrt.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix; non‑negative and on the original
        count scale.
    """

    # ------------------------------------------------------------------ #
    # 1. Imports (local to avoid side‑effects when the module is imported)
    # ------------------------------------------------------------------ #
    import warnings

    # ------------------------------------------------------------------ #
    # 2. Basic conversion & sanity check
    # ------------------------------------------------------------------ #
    X = toarray(X).astype(np.float64)          # dense float matrix
    if X.ndim != 2:
        raise ValueError("`X` must be a 2‑D array (cells × genes)")

    n_cells, n_genes = X.shape
    if verbose:
        print("[magic_denoise] Input shape :", X.shape)

    # ------------------------------------------------------------------ #
    # 3. Preserve original library sizes – we will restore them after diffusion
    # ------------------------------------------------------------------ #
    original_libsize = X.sum(axis=1)           # (n_cells,)

    # ------------------------------------------------------------------ #
    # 4. Variance stabilising transform (Anscombe ≈ sqrt) – **do NOT**
    #    normalise per cell at this stage (reversed‑normalisation!)
    # ------------------------------------------------------------------ #
    if anscombe:
        X_vst = _anscombe_transform(X)         # sqrt(x + 3/8)
    else:
        X_vst = np.sqrt(X)                     # plain sqrt

    # ------------------------------------------------------------------ #
    # 5. Optional gene‑wise scaling (z‑score like) – operates on VST data
    # ------------------------------------------------------------------ #
    if scale_genes:
        X_work, gene_std = _gene_scale(X_vst, min_std=min_gene_std)
    else:
        gene_std = np.ones(n_genes, dtype=np.float64)
        X_work = X_vst

    # ------------------------------------------------------------------ #
    # 6. Build the affinity graph (core of MAGIC)
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    # If the number of genes is smaller than the requested PCA dimension we
    # skip the PCA step (the Graph class accepts ``n_pca=None`` for that).
    n_pca_use = None if (n_pca is not None and n_genes <= n_pca) else n_pca

    if verbose:
        print("[magic_denoise] Building graph – knn:", knn,
              "knn_max:", knn_max, "decay:", decay,
              "n_pca:", n_pca_use, "solver:", solver)

    # Graph construction (handles both dense and sparse inputs)
    graph = graphtools.Graph(
        X_work,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                     # sparse Markov operator

    # ------------------------------------------------------------------ #
    # 7. Choose the data representation according to the solver
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        # low‑rank Nyström representation (fast, memory‑efficient)
        data = graph.data_nu
    elif solver == "exact":
        data = to_array_or_spmatrix(graph.data)
    else:
        raise ValueError("`solver` must be 'approximate' or 'exact'")

    # ------------------------------------------------------------------ #
    # 8. Diffusion (t steps of the Markov operator)
    # ------------------------------------------------------------------ #
    data_imputed = toarray(data)               # dense (cells × features)
    if verbose:
        print("[magic_denoise] Diffusing – t =", t)
    for _ in range(t):
        # diff_op is row‑stochastic → each row becomes a weighted sum of neighbours
        data_imputed = diff_op.dot(data_imputed)

    # If we used the Nyström approximation we have to map back to the original
    # feature space.
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------ #
    # 9. Undo gene‑wise scaling
    # ------------------------------------------------------------------ #
    data_imputed = data_imputed * gene_std[None, :]   # broadcasting over rows

    # ------------------------------------------------------------------ #
    # 10. Inverse variance‑stabilising transform – back to pseudo‑counts
    # ------------------------------------------------------------------ #
    if anscombe:
        imputed_counts = _inverse_anscombe(data_imputed)
    else:
        imputed_counts = np.square(data_imputed)

    # Numerical safety – negative values can arise from rounding errors
    imputed_counts[imputed_counts < 0] = 0.0

    # ------------------------------------------------------------------ #
    # 11. **Re‑normalise per cell** – bring each cell back to its original
    #     library size (the “reversed‑normalisation” step)
    # ------------------------------------------------------------------ #
    imputed_rescaled = _cell_size_rescale(imputed_counts, original_libsize)

    # ------------------------------------------------------------------ #
    # 12. Convex blend with the raw counts to avoid over‑smoothing.
    #     The blend keeps a fraction of the original signal, which is
    #     especially helpful for rare transcripts and for reducing MSE.
    # ------------------------------------------------------------------ #
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("`blend_alpha` must be between 0 and 1")
    denoised = blend_alpha * imputed_rescaled + (1.0 - blend_alpha) * X

    # Final safeguard – non‑negative values only
    denoised[denoised < 0] = 0.0

    if verbose:
        tot_before = X.sum()
        tot_after = denoised.sum()
        print("[magic_denoise] Finished – total counts before:",
              tot_before, "after:", tot_after)
        print("[magic_denoise]   per‑cell library‑size correlation:",
              np.corrcoef(original_libsize, denoised.sum(axis=1))[0, 1])

    return denoised
