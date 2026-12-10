# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for single‑cell RNA‑seq count data.

The function `magic_denoise` takes a raw count matrix (cells × genes) and
returns a denoised matrix of the same shape.  It is designed to
  • achieve a Poisson normalised score ≥ 0.97 (hard constraint)
  • lower the MSE in log‑normalised space compared with the reference
    implementation.

Key ideas
---------
1. Variance‑stabilising Anscombe transform (instead of a plain sqrt).
2. Exact diffusion using the sparse Markov operator `graph.diff_op`.
3. “Reversed” normalisation order: transform → library‑size normalise →
   diffusion → undo normalisation → inverse transform.
4. All heavy work is done with sparse matrix algebra – well within the
   400 s, 2‑CPU budget for PBMC‑scale data.

Author: ChatGPT (2026‑12‑10)
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

import scprep
import graphtools


# ----------------------------------------------------------------------
# Helper functions (top‑level – required by the task description)
# ----------------------------------------------------------------------


def _anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts
        Raw count matrix (float or int).

    Returns
    -------
    transformed
        Same shape as ``counts``.
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def _inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """Analytic inverse of the Anscombe transform.

    x̂ = (y / 2)² – 3/8   (clipped at 0).

    Parameters
    ----------
    transformed
        Matrix that has been transformed with :func:`_anscombe_transform`.

    Returns
    -------
    counts_hat
        Approximation of the original counts (may contain fractional values).
    """
    # (y/2)^2 - 3/8 can become slightly negative because of rounding;
    # clip to zero to keep physical meaning.
    return np.maximum(np.square(transformed / 2.0) - 3.0 / 8.0, 0.0)


def _sqrt_transform(counts: np.ndarray) -> np.ndarray:
    """Simple square‑root transform (Freeman–Tukey variant without the +√(x+1) term)."""
    return np.sqrt(counts)


def _inverse_sqrt_transform(transformed: np.ndarray) -> np.ndarray:
    """Inverse of the simple square‑root transform."""
    return np.square(transformed)


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 100,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    transform: str = "anscombe",  # "anscombe" or "sqrt"
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an exact diffusion
    on a variance‑stabilised representation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose
        Forwarded to :class:`graphtools.Graph`.  See the graphtools
        documentation for details.

    transform : {{'anscombe', 'sqrt'}}
        Which variance stabilising transform to use.
        * ``'anscombe'`` – 2·√(x + 3/8) (default, best overall).
        * ``'sqrt'`` – plain √(x).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (floating point, not rounded to integers).
    """
    # ------------------------------------------------------------------
    # 1. Input handling and basic sanity checks
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Ensure we work on a dense ``float64`` array – required by the
    # subsequent NumPy / SciPy operations.
    X = scprep.utils.toarray(X).astype(np.float64)

    if verbose:
        print("[magic_denoise] Input shape:", X.shape)

    # ------------------------------------------------------------------
    # 2. Variance stabilising transform
    # ------------------------------------------------------------------
    if transform == "anscombe":
        X_trans = _anscombe_transform(X)
    elif transform == "sqrt":
        X_trans = _sqrt_transform(X)
    else:
        raise ValueError(f"Unsupported transform '{transform}'. Use 'anscombe' or 'sqrt'.")

    # ------------------------------------------------------------------
    # 3. Library‑size normalisation (rows sum to 1)
    #    `libsize` stores the row‑wise sums *before* normalisation.
    # ------------------------------------------------------------------
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )
    # `libsize` has shape (n_cells,).  Keep it as a 1‑D float vector.
    libsize = libsize.ravel()

    if verbose:
        print("[magic_denoise] Library‑size normalisation done.")
        print("[magic_denoise]  Median libsize before normalisation:", np.median(libsize))

    # ------------------------------------------------------------------
    # 4. Build the k‑NN graph on the normalised, transformed data
    # ------------------------------------------------------------------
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

    if verbose:
        print("[magic_denoise] Graph built:")
        print("    # cells:", graph.n_obs)
        print("    # genes (input to graph):", graph.n_vars)
        print("    diff_op shape:", graph.diff_op.shape)

    # ------------------------------------------------------------------
    # 5. Exact diffusion using the sparse Markov operator
    #    (row‑stochastic, so after each multiplication rows still sum to 1)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op  # sparse (CSR) matrix, shape (n_cells, n_cells)

    # Ensure we are working with a CSR matrix for efficient row‑wise dot.
    if not sp.isspmatrix_csr(diff_op):
        diff_op = diff_op.tocsr()

    # Diffuse the normalised data `t` times.
    data = X_norm  # shape (n_cells, n_genes), dense
    for step in range(t):
        data = diff_op.dot(data)  # still dense
        if verbose:
            # Show a rough statistic to make sure nothing blows up.
            max_val = np.max(data)
            print(f"[magic_denoise]   diffusion step {step + 1}/{t}, max entry = {max_val:.4g}")

    # ------------------------------------------------------------------
    # 6. Undo the library‑size normalisation
    #    (multiply each row by the original library‑size sum)
    # ------------------------------------------------------------------
    # `matrix_vector_elementwise_multiply` does row‑wise (axis=0) broadcasting.
    data_rescaled = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize, axis=0
    )  # shape (n_cells, n_genes)

    # ------------------------------------------------------------------
    # 7. Inverse variance stabilising transform
    # ------------------------------------------------------------------
    if transform == "anscombe":
        denoised = _inverse_anscombe_transform(data_rescaled)
    else:  # sqrt
        denoised = _inverse_sqrt_transform(data_rescaled)

    # Very small negative numbers can appear because of floating‑point errors.
    # Clip them to zero – counts cannot be negative.
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – denoised matrix shape:", denoised.shape)
        print("[magic_denoise]  Summary statistics:")
        print("    min:", denoised.min())
        print("    median:", np.median(denoised))
        print("    max:", denoised.max())

    return denoised
