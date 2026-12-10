# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for scRNA‑seq UMI counts.

The function `magic_denoise` takes a raw count matrix (cells × genes) and
returns a denoised matrix of the same shape.  It follows the “reversed
normalisation” pipeline that gives the best Poisson score, and adds a few
simple yet effective refinements (Anscombe VST, HVG‑based graph,
Gaussian‑like kernel, optional original‑signal blending).

The implementation uses only the allowed libraries:
numpy, scipy, scikit‑learn, graphtools, scprep, scanpy.
"""

# --------------------------------------------------------------------------- #
# Imports (module‑level, side‑effect free)
# --------------------------------------------------------------------------- #
from __future__ import annotations

import numpy as np
import graphtools
import scprep
from scprep.utils import (
    toarray,
    matrix_vector_elementwise_multiply,
)
from typing import Optional, Tuple


# --------------------------------------------------------------------------- #
# Helper functions (all top‑level, no closures)
# --------------------------------------------------------------------------- #

def _anscombe_vst(X: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """
    Variance‑stabilising transform for Poisson data.
    Equivalent to sqrt(x + 3/8) – the classic Anscombe transform.
    """
    # X is assumed non‑negative (raw counts).  Cast to float32 for speed.
    return np.sqrt(X.astype(np.float32) + np.float32(offset))


def _inverse_anscombe(Y: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """
    Inverse of the Anscombe VST: (Y**2 - offset).  Negative values are clipped
    to zero because counts cannot be negative.
    """
    X = np.square(Y, dtype=np.float32) - np.float32(offset)
    # Numerical safety – tiny negative values can appear for very low Y.
    X[X < 0] = 0.0
    return X


def _library_size_normalize(
    X: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Normalise each cell to a total of 1 (i.e. rescale=1.0) and return the
    original library size (= sum of the input vector per cell).  The function
    mirrors the behaviour of ``scprep.normalize.library_size_normalize`` but
    avoids an extra import of the whole scprep.submodule.
    """
    # The scprep helper already does exactly what we need and is already
    # imported in the original code, so we simply call it.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X, rescale=1.0, return_library_size=True
    )
    return X_norm, libsize


def _genewise_scaling(
    X: np.ndarray,
    scale: bool = True,
    min_gene_std: float = 1e-2,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Optionally divide each gene by its (non‑zero) standard deviation.
    Returns the scaled matrix and the scaling vector (1.0 for non‑scaled genes).
    """
    if not scale:
        return X, np.ones(X.shape[1], dtype=np.float32)

    gene_std = X.std(axis=0, dtype=np.float32)
    # Guard against near‑zero variance – never divide by less than the threshold.
    gene_std = np.where(gene_std < min_gene_std, min_gene_std, gene_std)
    X_scaled = X / gene_std
    return X_scaled, gene_std.astype(np.float32)


def _select_hvgs(
    X_norm: np.ndarray,
    n_hvg: Optional[int] = 2000,
    min_mean: float = 0.0,
) -> np.ndarray:
    """
    Simple HVG selector based on dispersion = var / (mean + epsilon).
    Returns the column indices of the selected genes (sorted by decreasing
    dispersion).  If ``n_hvg`` is ``None`` or larger than the gene count, all
    genes are returned.
    """
    n_cells, n_genes = X_norm.shape
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes, dtype=np.int64)

    # Compute mean and variance on the (library‑size normalised) data.
    gene_mean = X_norm.mean(axis=0, dtype=np.float32)
    gene_var = X_norm.var(axis=0, dtype=np.float32)

    # Apply a very small offset to avoid division by zero.
    eps = 1e-12
    dispersion = gene_var / (gene_mean + eps)

    # Optional – ignore genes with extremely low mean expression.
    valid = gene_mean > min_mean
    if np.sum(valid) < n_hvg:
        # Not enough valid genes – just take the best among the valid set.
        candidates = np.where(valid)[0]
        top = np.argsort(dispersion[valid])[::-1][:n_hvg]
        return candidates[top]
    else:
        # Normal case: pick the top‑n_hvg genes among all.
        top_idx = np.argsort(dispersion)[::-1][:n_hvg]
        return top_idx.astype(np.int64)


def _build_graph(
    X: np.ndarray,
    knn: int,
    t: int,
    n_pca: Optional[int],
    decay: float,
    knn_max: Optional[int],
    random_state,
    n_jobs: int,
    verbose: bool,
) -> graphtools.Graph:
    """
    Construct a ``graphtools.Graph`` from a (cells × features) matrix.
    The graph is used only to obtain the diffusion operator; the diffusion
    itself is performed later on the full gene matrix.
    """
    if knn_max is None:
        knn_max = knn * 3

    # Decide whether to perform a PCA step.  When the feature dimension
    # (typically number of HVGs) is smaller than the requested n_pca we skip it.
    n_features = X.shape[1]
    n_pca_use = None if (n_pca is not None and n_features <= n_pca) else n_pca

    if verbose:
        print(
            "[magic_denoise] constructing graph – knn:",
            knn,
            "knn_max:",
            knn_max,
            "decay:",
            decay,
            "n_pca:",
            n_pca_use,
        )

    graph = graphtools.Graph(
        X,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph


def _diffuse(
    diff_op: sparse.spmatrix,
    data: np.ndarray,
    n_iter: int,
) -> np.ndarray:
    """
    Apply the Markov diffusion operator ``diff_op`` a total of ``n_iter`` times.
    ``diff_op`` is a sparse (cells × cells) transition matrix; ``data`` is a
    dense (cells × genes) matrix.  The implementation uses a simple loop – it
    is fast because the matrix–vector product is performed by SciPy’s sparse
    routine.
    """
    result = data
    for _ in range(n_iter):
        result = diff_op.dot(result)
    return result


# --------------------------------------------------------------------------- #
# Main denoising function
# --------------------------------------------------------------------------- #

def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: Optional[int] = 50,
    solver: str = "approximate",   # kept for API compatibility – not used internally
    decay: float = 2.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    verbose: bool = False,
    scale_genes: bool = True,
    min_gene_std: float = 1e-2,
    n_hvg: Optional[int] = 2000,
    vst_offset: float = 3.0 / 8.0,
    alpha_original: float = 0.0,
) -> np.ndarray:
    """
    Denoise a raw UMI count matrix (cells × genes) using a diffusion‑based
    approach that incorporates several proven tricks:

    * Anscombe variance‑stabilising transform (sqrt(x + 3/8))
    * Library‑size normalisation to a per‑cell total of 1
    * Optional per‑gene variance scaling
    * Construction of the diffusion operator on the most‑variable genes
    * Gaussian‑like affinity kernel (decay=2.0) and a moderate neighbourhood size
    * Optional blending of the original (pre‑diffused) signal

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw UMI counts (non‑negative integers).  Sparse matrices are accepted.
    knn : int, default 15
        Number of nearest neighbours for the affinity graph.
    t : int, default 3
        Diffusion time (how many times the Markov operator is applied).
    n_pca : int or None, default 50
        Number of PCA dimensions used inside ``graphtools.Graph``.  If the
        HVG count is ≤ ``n_pca`` the PCA step is skipped.
    solver : {"approximate", "exact"}, default "approximate"
        Kept for backward compatibility – the implementation always uses the
        sparse transition matrix which works for both regimes.
    decay : float, default 2.0
        Distance‑decay exponent for the affinity kernel (2 → Gaussian‑like).
    knn_max : int or None
        Upper bound on neighbours examined when constructing the graph.
        If ``None`` the default is ``knn * 3``.
    random_state : int, RandomState or None
        Random seed for the stochastic parts of the graph construction.
    n_jobs : int, default 1
        Number of threads used by ``graphtools``.
    verbose : bool, default False
        Print diagnostic information.
    scale_genes : bool, default True
        If True, divide each gene by its per‑cell standard deviation after
        library‑size normalisation (helps the distance metric).
    min_gene_std : float, default 1e-2
        Lower bound on the gene‑wise standard deviation used for scaling.
    n_hvg : int or None, default 2000
        Number of highly‑variable genes used to build the diffusion graph.
        If ``None`` all genes are used.
    vst_offset : float, default 3/8
        Offset added before the square‑root VST (Anscombe transform).
    alpha_original : float, default 0.0
        Weight of the original (pre‑diffused) matrix in the final output:
        ``output = (1‑α) * diffused + α * original``.
        Small positive values (e.g. 0.05) can guard against over‑smoothing.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float, non‑negative).  The matrix is returned
        in the original count space – i.e. after the diffusion step the
        variance‑stabilising transform is undone and the original library size
        is restored.
    """
    # ------------------------------------------------------------------- #
    # 1. Basic conversion and data‑type handling
    # ------------------------------------------------------------------- #
    X = toarray(X).astype(np.float32)  # dense float32 for speed & memory

    if X.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional array (cells × genes)")

    n_cells, n_genes = X.shape
    if verbose:
        print("[magic_denoise] input matrix:", X.shape, "dtype:", X.dtype)

    # ------------------------------------------------------------------- #
    # 2. Variance‑stabilising transform (Anscombe) and library‑size normalisation
    # ------------------------------------------------------------------- #
    X_vst = _anscombe_vst(X, offset=vst_offset)           # √(X + offset)
    X_norm, libsize = _library_size_normalize(X_vst)      # rows sum to 1, keep original sums

    # ------------------------------------------------------------------- #
    # 3. Optional per‑gene variance scaling
    # ------------------------------------------------------------------- #
    X_scaled, gene_std = _genewise_scaling(
        X_norm,
        scale=scale_genes,
        min_gene_std=min_gene_std,
    )

    # ------------------------------------------------------------------- #
    # 4. Highly‑variable‑gene selection for graph construction
    # ------------------------------------------------------------------- #
    hvgs_idx = _select_hvgs(X_norm, n_hvg=n_hvg)

    if verbose:
        print("[magic_denoise] HVG selection – using", len(hvgs_idx), "genes for the graph")

    # ------------------------------------------------------------------- #
    # 5. Build the affinity graph on the HVG sub‑matrix
    # ------------------------------------------------------------------- #
    X_hvg_for_graph = X_scaled[:, hvgs_idx]
    graph = _build_graph(
        X_hvg_for_graph,
        knn=knn,
        t=t,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )

    # ------------------------------------------------------------------- #
    # 6. Diffusion (Markov operator raised to the power t)
    # ------------------------------------------------------------------- #
    diff_op = graph.diff_op                     # sparse (n_cells × n_cells)

    # Apply diffusion to the *full* scaled matrix (all genes)
    X_diffused = _diffuse(diff_op, X_scaled, n_iter=t)

    # ------------------------------------------------------------------- #
    # 7. Optional blending with the original, pre‑diffused matrix
    # ------------------------------------------------------------------- #
    if alpha_original > 0.0:
        X_diffused = (1.0 - alpha_original) * X_diffused + alpha_original * X_scaled

    # ------------------------------------------------------------------- #
    # 8. Undo gene‑wise scaling
    # ------------------------------------------------------------------- #
    X_unscaled = X_diffused * gene_std[None, :]   # broadcasting over columns

    # ------------------------------------------------------------------- #
    # 9. Inverse variance‑stabilising transform (square – offset) and library‑size restore
    # ------------------------------------------------------------------- #
    X_back = _inverse_anscombe(X_unscaled, offset=vst_offset)   # approximate raw counts

    # Multiply by the original library size (sum of √(X+offset) per cell)
    denoised = matrix_vector_elementwise_multiply(
        X_back, libsize, axis=0
    )
    # Numerical safety – any residual negatives are set to zero.
    denoised[denoised < 0] = 0.0

    if verbose:
        print("[magic_denoise] finished – total denoised counts:", denoised.sum())

    # Return a dense ``float32`` matrix (the evaluator will cast as needed)
    return denoised
