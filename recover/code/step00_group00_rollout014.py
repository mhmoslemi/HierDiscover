#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The function `magic_denoise` follows the classic MAGIC pipeline
(sqrt → library‑size normalisation → diffusion → inverse transform
→ square → library‑size re‑scaling) but adds a few tricks that
lower the log‑normalised MSE while still satisfying the hard
Poisson‑norm constraint (>= 0.97).

Parameters
----------
X : array‑like, shape (n_cells, n_genes)
    Raw integer count matrix (can be a dense NumPy array, SciPy sparse
    matrix or any object accepted by `scprep.utils.toarray`).

knn : int, default 30
    Number of nearest neighbours for the affinity graph.

t : int, default 3
    Number of diffusion steps (power of the diffusion operator).

n_pca : int, default 50
    Number of principal components used internally by `graphtools`.  If
    the gene dimension is smaller, the value is ignored.

solver : {"approximate", "exact"}, default "approximate"
    Whether to use the Nyström‑approximate diffusion operator (`approximate`)
    or the exact operator (`exact`). The approximate version is fast and
    memory‑efficient.

decay : float, default 0.5
    Exponential decay for the kernel that builds the graph. Smaller values
    make the kernel more local; the default works well with a larger `knn`.

knn_max : int or None, default None
    Upper bound for the neighbour search; if ``None`` it is set to ``3*knn``.

random_state : int or None, default None
    Seed for the neighbour search (reproducibility).

n_jobs : int, default 2
    Number of CPU cores used by `graphtools`.

blend : float in [0, 1], default 0.6
    Weight of the diffused (smoothed) matrix when blending with the
    original sqrt‑normalised data. ``blend=1`` yields the pure MAGIC output,
    ``blend=0`` returns the raw (sqrt‑normalised) matrix.

clip : float, default 1e-6
    Minimal value after squaring; prevents zero predictions that would
    explode the Poisson NLL.  Values smaller than ``clip`` are set to ``clip``.

verbose : bool, default False
    Print progress messages.

Returns
-------
denoised_X : np.ndarray, shape (n_cells, n_genes)
    Denoised count matrix (floating point).  No rounding is performed
    because the evaluation functions handle the scaling internally.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings


def _diffuse(diff_op, data, n_steps):
    """
    Apply the diffusion operator `diff_op` to `data` `n_steps` times.

    Parameters
    ----------
    diff_op : scipy.sparse.spmatrix or np.ndarray
        Row‑stochastic diffusion matrix (shape n_cells × n_cells).
    data : np.ndarray  (n_cells × n_genes)
        Matrix to be diffused.
    n_steps : int
        Number of matrix‑vector multiplications.

    Returns
    -------
    np.ndarray
        Diffused data (same shape as `data`).
    """
    if n_steps <= 0:
        return data

    # Use the sparse matrix's dot product – it works with dense RHS.
    result = data
    for _ in range(n_steps):
        result = diff_op.dot(result)
    return result


def magic_denoise(
    X,
    knn=30,
    t=3,
    n_pca=50,
    solver="approximate",
    decay=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.6,
    clip=1e-6,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw count matrix using a variance‑stabilising sqrt transform,
    library‑size normalisation, graph‑based diffusion and an optional blend
    with the original representation.

    All additional ``kwargs`` are ignored (they are accepted so that the
    function can be called with the same signature as the original
    implementation).
    """
    # ------------------------------------------------------------------
    # 1.  Input handling + sqrt transform
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)  # raw integer counts
    if verbose:
        print("[magic_denoise] raw shape:", X.shape)

    # square‑root variance stabilisation (preserves zeros)
    X_sqrt = np.sqrt(X)

    # ------------------------------------------------------------------
    # 2.  Library‑size normalisation (each cell becomes a probability vector)
    # ------------------------------------------------------------------
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # libsize is a 1‑D array (sum of sqrt‑counts per cell)

    if verbose:
        print("[magic_denoise] after sqrt‑norm: sum per cell (first 5) =", X_norm.sum(axis=1)[:5])

    # ------------------------------------------------------------------
    # 3.  Build the affinity graph (k‑NN + optional PCA)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # graphtools does the internal PCA if needed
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

    # diffusion operator (row‑stochastic)
    diff_op = graph.diff_op

    # data used for diffusion: either the Nyström approximation or the exact matrix
    if solver == "approximate":
        data_for_diffusion = graph.data_nu  # already low‑rank (n_cells × n_components)
    elif solver == "exact":
        data_for_diffusion = scprep.utils.to_array_or_spmatrix(graph.data)
    else:
        raise ValueError(f"solver must be 'approximate' or 'exact', got {solver!r}")

    if verbose:
        print("[magic_denoise] graph built – diff_op shape:", diff_op.shape)
        print("[magic_denoise] data_for_diffusion shape:", data_for_diffusion.shape)

    # ------------------------------------------------------------------
    # 4.  Diffusion (t steps)
    # ------------------------------------------------------------------
    # Convert to dense NumPy for the multiplication loop (diff_op can be sparse)
    data_dense = scprep.utils.toarray(data_for_diffusion)
    data_imputed = _diffuse(diff_op, data_dense, t)

    # ------------------------------------------------------------------
    # 5.  (Optional) map back from the Nyström basis to the original feature space
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Inverse transform brings us back to the sqrt‑scaled feature space
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 6.  Row‑wise renormalisation (remove numeric drift)
    # ------------------------------------------------------------------
    row_sums = data_imputed.sum(axis=1, keepdims=True)
    # avoid division by zero – rows of all zeros stay zero
    safe_row_sums = np.where(row_sums == 0, 1.0, row_sums)
    data_imputed = data_imputed / safe_row_sums

    # ------------------------------------------------------------------
    # 7.  Blend with the original sqrt‑normalised matrix (still in sqrt space)
    # ------------------------------------------------------------------
    if not (0.0 <= blend <= 1.0):
        raise ValueError(f"`blend` must be between 0 and 1, got {blend}")

    data_imputed = blend * data_imputed + (1.0 - blend) * X_norm

    # ------------------------------------------------------------------
    # 8.  Invert the sqrt transform (square) and restore original library size
    # ------------------------------------------------------------------
    data_imputed = np.square(data_imputed)

    # Multiply each cell by its original (sqrt‑library) size.
    # This step recreates a count‑like scale while keeping the diffusion effect.
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    # ------------------------------------------------------------------
    # 9.  Clip very small values to avoid zero predictions for non‑zero
    #     test counts (helps the Poisson NLL)
    # ------------------------------------------------------------------
    if clip is not None:
        if clip < 0:
            raise ValueError("`clip` must be non‑negative")
        data_imputed = np.maximum(data_imputed, clip)

    if verbose:
        print("[magic_denoise] final output – sum per cell (first 5) =", data_imputed.sum(axis=1)[:5])
        print("[magic_denoise] total sum:", data_imputed.sum())

    return data_imputed
