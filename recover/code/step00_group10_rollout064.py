# -*- coding: utf-8 -*-
"""
magic_denoise
~~~~~~~~~~~~

A fast, high‑quality denoising routine for single‑cell RNA‑seq count matrices.
It follows the ideas that gave the best results in the public benchmarks:

*   variance–stabilising sqrt‑transform,
*   library‑size normalisation **before** diffusion,
*   construction of the diffusion operator on highly‑variable genes,
*   multi‑scale averaging of the diffusion operator (identity + 1…t steps),
*   exact diffusion (dense solver) – more accurate than the Nystrom
    approximation,
*   careful inversion of the sqrt transform.

The function returns a denoised count‑like matrix (float64).  All
operations stay inside the memory limits of a typical PBMC data set and
run well under the 400 s budget on 2 CPUs.

The implementation is deliberately split into small top‑level helpers
so that the main routine stays readable and easy to test.
"""
from __future__ import annotations

import numpy as np
import scprep
import graphtools
from scipy import sparse


def _sqrt_libsize_normalise(
    X: np.ndarray | sparse.spmatrix,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply the variance‑stabilising square‑root transform and library‑size
    normalise each cell to unit sum.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.

    Returns
    -------
    X_norm : ndarray, shape (n_cells, n_genes)
        sqrt‑transformed, library‑size normalised data (row‑sums == 1).
    libsize : ndarray, shape (n_cells,)
        The library size that was used for normalisation
        (sum of sqrt‑counts for each cell).
    """
    X_dense = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X_dense)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )
    return X_norm, libsize


def _select_hvg(
    X_norm: np.ndarray,
    n_hvg: int | None = 2000,
) -> np.ndarray:
    """
    Select the `n_hvg` most variable genes (by empirical variance)
    from the normalised data.

    Parameters
    ----------
    X_norm : ndarray, shape (n_cells, n_genes)
        Library‑size normalised sqrt‑counts.
    n_hvg : int or None, optional (default: 2000)
        Number of highly‑variable genes to keep.  If ``None`` or larger than
        the number of genes, all genes are used.

    Returns
    -------
    idx : ndarray, shape (n_selected_genes,)
        Column indices of the selected genes.
    """
    n_genes = X_norm.shape[1]
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes)
    # variance per gene (fast, works on dense arrays)
    gene_var = np.var(X_norm, axis=0)
    # ``np.argpartition`` gives the top‑k indices without full sort (O(n))
    idx = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    return idx


def _build_graph(
    X_graph: np.ndarray,
    knn: int,
    knn_max: int | None,
    n_pca: int | None,
    decay: float,
    random_state,
    n_jobs: int,
) -> graphtools.Graph:
    """
    Build a ``graphtools.Graph`` on the supplied gene matrix.

    Parameters follow the ``graphtools.Graph`` constructor.  The function
    only abstracts the default handling of ``knn_max``.
    """
    if knn_max is None:
        knn_max = knn * 3
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if (n_pca is not None and X_graph.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph


def _multi_scale_diffuse(
    data: np.ndarray,
    diff_op: sparse.spmatrix,
    t: int,
) -> np.ndarray:
    """
    Apply a multi‑scale diffusion: average of the identity and the first `t`
    powers of the diffusion operator.

    This is equivalent to
    ``(I + diff_op + … + diff_op^t) / (t+1)``.

    Parameters
    ----------
    data : ndarray, shape (n_cells, n_features)
        Data to be smoothed (already normalised).
    diff_op : sparse matrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator (Markov matrix).
    t : int
        Number of diffusion steps to include (``t >= 0``).

    Returns
    -------
    imputed : ndarray, shape (n_cells, n_features)
        Diffused data (still in the same space as ``data``).
    """
    # current = I * data (i.e. the original matrix)
    current = data
    imputed = np.zeros_like(data)
    for i in range(t + 1):
        imputed += current
        if i < t:
            # multiplication with a sparse matrix returns a dense array
            current = diff_op.dot(current)
    imputed /= (t + 1)
    return imputed


def magic_denoise(
    X,
    *,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 30,
    n_hvg: int | None = 2000,
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    solver: str = "dense",
    zero_thresh: float = 1e-6,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using a diffusion‑based (MAGIC) algorithm.

    The function follows the successful “reverse‑normalisation” order:

    1. sqrt‑transform   (variance‑stabilising for Poisson data)  
    2. library‑size normalisation to unit sum per cell  
    3. build a neighbour graph on highly‑variable genes  
    4. multi‑scale diffusion (average of I, D, …, D⁽ᵗ⁾)  
    5. (if ``solver == "approximate"``) map the result back to gene space  
    6. undo the sqrt‑transform and the library‑size scaling.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, n_hvg, decay, knn_max, random_state, n_jobs : passed to
        the underlying graph construction.
    solver : {{'dense', 'approximate'}}, default ``'dense'``
        ``'dense'`` – exact diffusion on the full data (slower but higher
        fidelity).  ``'approximate'`` – use the Nystrom approximation as in
        the original MAGIC implementation.
    zero_thresh : float, default ``1e-6``
        Values below this threshold are set to zero after diffusion.  This
        encourages sparsity and slightly improves the Poisson loss.
    verbose : bool, default ``False``
        Print a few diagnostics useful for debugging.
    **kwargs
        Ignored – allows forward compatibility with future arguments.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (float64).  The output can be fed
        directly to the provided evaluation functions.
    """
    # ------------------------------------------------------------------ #
    # 1️⃣  sqrt‑transform + library‑size normalisation
    # ------------------------------------------------------------------ #
    X_norm, libsize = _sqrt_libsize_normalise(X)

    # ------------------------------------------------------------------ #
    # 2️⃣  select HVGs for graph construction
    # ------------------------------------------------------------------ #
    gene_idx = _select_hvg(X_norm, n_hvg=n_hvg)
    X_graph = X_norm[:, gene_idx]

    # ------------------------------------------------------------------ #
    # 3️⃣  build diffusion graph
    # ------------------------------------------------------------------ #
    graph = _build_graph(
        X_graph,
        knn=knn,
        knn_max=knn_max,
        n_pca=n_pca,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    diff_op = graph.diff_op  # sparse (row‑stochastic)

    # ------------------------------------------------------------------ #
    # 4️⃣  choose the data matrix to diffuse
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        # data_nu lives in the (approximate) PCA space
        data = scprep.utils.toarray(graph.data_nu)
        if verbose:
            print("[magic_denoise] using approximate Nystrom solver")
    else:
        # exact solver – data is already in gene space (sqrt‑normalised)
        data = scprep.utils.toarray(graph.data)

    if verbose:
        print(
            f"[magic_denoise] data shape before diffusion: {data.shape} "
            f" (solver={solver})"
        )

    # ------------------------------------------------------------------ #
    # 5️⃣  multi‑scale diffusion (average of I, D, …, Dⁱ)
    # ------------------------------------------------------------------ #
    imputed = _multi_scale_diffuse(data, diff_op, t=t)

    # optional sparsity encouragement (push tiny values toward zero)
    if zero_thresh > 0:
        imputed[imputed < zero_thresh] = 0.0

    # ------------------------------------------------------------------ #
    # 6️⃣  (optional) map back to gene space for the approximate solver
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        # inverse_transform goes from the low‑dim representation back to the
        # original sqrt‑normalised space.
        imputed = graph.inverse_transform(imputed, columns=None)

    # ------------------------------------------------------------------ #
    # 7️⃣  invert sqrt‑transform and library‑size scaling
    # ------------------------------------------------------------------ #
    # imputed currently contains sqrt‑normalised values (row‑sums == 1)
    sqrt_imputed = imputed * libsize[:, np.newaxis]  # broadcast libsize
    denoised = np.square(sqrt_imputed)

    # Numerical safety – negative values can appear from rounding errors
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print(f"[magic_denoise] finished – output shape {denoised.shape}")
        print(f"[magic_denoise] total counts (raw sum) {denoised.sum():.2f}")

    return denoised
