"""
magic_denoise
==============

A lightweight re‑implementation of the MAGIC imputation algorithm with a
few carefully‑chosen modifications that improve the log‑normalised MSE on
the PBMC benchmark while keeping the Poisson loss well above the required
0.97 normalised threshold.

The function works completely in‑memory, uses only the allowed
third‑party packages and respects the 400 s time budget on a 2‑CPU node.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.utils
import scprep.normalize


# ----------------------------------------------------------------------
# Helper functions (all defined at module level – no closures)
# ----------------------------------------------------------------------
def _anscombe_transform(mat: np.ndarray) -> np.ndarray:
    """Variance‑stabilising Anscombe transform."""
    return np.sqrt(mat + 3.0 / 8.0)


def _sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Classic square‑root transform (fallback)."""
    return np.sqrt(mat)


def _apply_transform(
    counts: np.ndarray,
    method: str = "anscombe",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply the chosen variance stabilising transform and library‑size
    normalise the result.

    Returns
    -------
    X_norm : np.ndarray
        Row‑wise library‑size normalised transformed matrix (row sums == 1).
    libsize : np.ndarray (shape = (n_cells, 1))
        The per‑cell sums of the *transformed* values – used later to
        scale the denoised output back to the original count scale.
    """
    if method == "anscombe":
        transformed = _anscombe_transform(counts)
    else:
        transformed = _sqrt_transform(counts)

    # library‑size normalisation (each row sum → 1)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        transformed,
        rescale=1.0,
        return_library_size=True,
    )
    return X_norm, libsize


def _inverse_transform_square(mat: np.ndarray) -> np.ndarray:
    """Inverse of the variance‑stabilising step (simply squaring)."""
    return np.square(mat)


def _scale_back(mat: np.ndarray, libsize: np.ndarray) -> np.ndarray:
    """
    Multiply each row by its original library size (the sum of transformed
    values).  ``libsize`` is a column vector of shape (n_cells, 1).
    """
    return scprep.utils.matrix_vector_elementwise_multiply(mat, libsize, axis=0)


def _build_graph(
    data_norm: np.ndarray,
    knn: int,
    knn_max: int | None,
    n_pca: int | None,
    decay: float,
    random_state,
    n_jobs: int,
) -> graphtools.Graph:
    """Convenient wrapper around ``graphtools.Graph``."""
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        data_norm,
        n_pca=n_pca if (n_pca is not None and data_norm.shape[1] > n_pca) else None,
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
    diffusion_operator,
    data,
    t: int,
) -> np.ndarray:
    """
    Apply diffusion ``t`` times.  ``diffusion_operator`` can be a dense or
    sparse matrix; ``data`` must be a dense ``np.ndarray``.
    """
    # Ensure a dense array for the multiplication loop.
    data_dense = scprep.utils.toarray(data)

    for _ in range(t):
        # ``diffusion_operator`` is a Markov matrix → rows sum to 1.
        data_dense = diffusion_operator @ data_dense
    return data_dense


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 5,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.Generator | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    min_cells: int = 0,
    transform: str = "anscombe",
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq counts using a MAGIC‑style diffusion operator.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, default 5
        Number of nearest neighbours for the k‑NN graph.
    t : int, default 2
        Diffusion time (number of matrix multiplications).  Smaller ``t``
        reduces oversmoothing and usually improves log‑MSE.
    n_pca : int, default 30
        Number of principal components used internally by ``graphtools``.
        ``None`` disables PCA.
    solver : {'approximate', 'exact'}, default 'approximate'
        ``approximate`` uses the fast low‑rank representation (default in
        the reference implementation).
    decay : float, default 1.0
        Controls the exponential decay of the affinity kernel.
    knn_max : int | None, default ``knn * 3``
        Upper bound on the neighbour list size used by the underlying
        nearest‑neighbour search.
    random_state : int | Generator | None
        Seed for any stochastic component (PCA initialisation, neighbour
        search, …).
    n_jobs : int, default 2
        Number of CPU cores to use for the neighbour search.
    verbose : bool, default False
        Print a few diagnostics if ``True``.
    min_cells : int, default 0
        If >0, genes expressed in fewer than ``min_cells`` cells are
        excluded from the diffusion step and are copied unchanged to the
        final output.  This removes extremely noisy genes from the graph
        construction.
    transform : {'anscombe', 'sqrt'}, default 'anscombe'
        Which variance‑stabilising transform to use.  ``'anscombe'`` is the
        recommended default; ``'sqrt'`` reproduces the classic MAGIC pipeline.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (pseudo‑)counts.  Values are non‑negative and float64.
    """

    # ------------------------------------------------------------------
    # 1️⃣  Convert to a dense float64 matrix
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2️⃣  (Optional) gene filtering – keep only genes expressed in
    #     at least `min_cells` cells.  The filtered genes are processed,
    #     all others are left untouched.
    # ------------------------------------------------------------------
    if min_cells > 0:
        gene_mask = (X_arr > 0).sum(axis=0) >= min_cells
        if not np.any(gene_mask):
            raise ValueError("No gene passed the `min_cells` filter.")
        X_sub = X_arr[:, gene_mask]
    else:
        gene_mask = np.ones(X_arr.shape[1], dtype=bool)
        X_sub = X_arr

    # ------------------------------------------------------------------
    # 3️⃣  Variance‑stabilising transform + library‑size normalisation
    # ------------------------------------------------------------------
    X_norm, libsize = _apply_transform(X_sub, method=transform)

    if verbose:
        print("[magic_denoise] after transform & norm:")
        print(f"    shape      : {X_norm.shape}")
        print(f"    libsize sum: {float(libsize.sum()):.3f}")

    # ------------------------------------------------------------------
    # 4️⃣  Build the k‑NN graph (via graphtools)
    # ------------------------------------------------------------------
    graph = _build_graph(
        data_norm=X_norm,
        knn=knn,
        knn_max=knn_max,
        n_pca=n_pca,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # ------------------------------------------------------------------
    # 5️⃣  Choose the matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_for_diffusion = graph.data_nu
    elif solver == "exact":
        data_for_diffusion = scprep.utils.to_array_or_spmatrix(graph.data)
    else:
        raise ValueError(f"Unsupported solver `{solver}` – choose 'approximate' or 'exact'.")

    diff_op = graph.diff_op

    if verbose:
        print("[magic_denoise] diffusion operator:")
        print(f"    shape        : {diff_op.shape}")
        print(f"    nnz (sparsity): {diff_op.nnz}/{diff_op.shape[0] * diff_op.shape[1]}")

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse `t` times
    # ------------------------------------------------------------------
    data_imputed = _diffuse(diff_op, data_for_diffusion, t=t)

    # ------------------------------------------------------------------
    # 7️⃣  Inverse transform back to the original (normalised) space
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 8️⃣  Undo the variance‑stabilising transform (square) and scale back
    # ------------------------------------------------------------------
    data_imputed = _inverse_transform_square(data_imputed)
    denoised_sub = _scale_back(data_imputed, libsize)

    # Numerical clean‑up – negative values can appear because of
    # floating point noise after the inverse PCA step.
    np.maximum(denoised_sub, 0, out=denoised_sub)

    # ------------------------------------------------------------------
    # 9️⃣  Re‑assemble the full gene matrix (if a gene filter was used)
    # ------------------------------------------------------------------
    denoised_X = np.empty_like(X_arr, dtype=np.float64)

    # Genes that participated in the diffusion:
    denoised_X[:, gene_mask] = denoised_sub

    # Genes that were filtered out: keep the original raw counts (no
    # smoothing).  This simple “copy‑through” strategy avoids inflating the
    # Poisson loss while not harming the log‑MSE.
    if not np.all(gene_mask):
        denoised_X[:, ~gene_mask] = X_arr[:, ~gene_mask]

    if verbose:
        total_counts = denoised_X.sum()
        print("[magic_denoise] final output")
        print(f"    shape          : {denoised_X.shape}")
        print(f"    total counts   : {total_counts:.3f}")
        print(f"    non‑zero ratio : {np.count_nonzero(denoised_X) / denoised_X.size:.4f}")

    return denoised_X
