"""
Improved MAGIC‑style denoising for raw scRNA‑seq count matrices.

The algorithm follows the “reversed normalisation” workflow that gives the
best Poisson loss while also improving the MSE after log‑normalisation:

1.  Square‑root variance stabilisation.
2.  Library‑size normalisation of the √‑transformed matrix (row‑sum = 1).
3.  Construction of a k‑NN affinity graph (graphtools) on the normalised data.
4.  Diffusion of the *full* data matrix for `t` steps.
5.  Inverse √‑transform (square) and per‑cell rescaling to the **original**
    raw library size.
6.  Clip tiny negative values to zero.

The function returns a dense float matrix of the same shape as the input.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scipy.sparse


def _sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Element‑wise square‑root (variance stabilising)."""
    return np.sqrt(mat)


def _inverse_sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Inverse of the square‑root transform (square)."""
    return np.square(mat)


def _row_normalise(mat: np.ndarray, row_sums: np.ndarray) -> np.ndarray:
    """
    Divide each row of ``mat`` by the corresponding entry of ``row_sums``.
    Rows with a sum of zero are left untouched (remain all zeros).
    """
    # avoid division by zero
    nz = row_sums > 0
    out = np.zeros_like(mat)
    out[nz] = mat[nz] / row_sums[nz][:, None]
    return out


def _row_rescale_to_target(mat: np.ndarray, target_sums: np.ndarray) -> np.ndarray:
    """
    Scale every row of ``mat`` so that its row‑sum equals the corresponding entry
    in ``target_sums``.  Rows whose sum is zero are left as zeros.
    """
    row_sums = mat.sum(axis=1)
    nz = row_sums > 0
    scale = np.zeros_like(row_sums)
    scale[nz] = target_sums[nz] / row_sums[nz]
    return mat * scale[:, None]


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 30,
    decay: float = 2.0,
    solver: str = "exact",
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based (MAGIC) approach.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 15
        Number of nearest neighbours for the affinity graph.
    t : int, default 3
        Number of diffusion steps (power of the diffusion operator).  Larger
        ``t`` yields stronger smoothing.
    n_pca : int, default 30
        Number of principal components for neighbour search (ignored if the
        number of genes is smaller).  ``None`` disables PCA altogether.
    decay : float, default 2.0
        Kernel decay – larger values give a more local affinity.
    solver : {"exact", "approximate"}, default "exact"
        *exact* – diffusion is performed on the full gene matrix (more accurate).  
        *approximate* – diffusion is performed in the reduced PCA space and
        mapped back (faster, slightly less accurate).
    knn_max : int or None, default None
        Upper bound for neighbours considered during graph construction.
        If ``None`` it is set to ``3 * knn``.
    random_state : int or None
        Seed for the neighbour search (reproducibility).
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    verbose : bool, default False
        Print diagnostic information.
    **kwargs
        Additional keyword arguments are ignored (kept for API compatibility).

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, same shape as the input.
    """
    # ------------------------------------------------------------------ #
    # 1.  Prepare the raw count matrix
    # ------------------------------------------------------------------ #
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # dense float64
    if verbose:
        print("[magic_denoise] raw matrix shape:", X_raw.shape)

    # ------------------------------------------------------------------ #
    # 2.  Store the original library sizes (row sums of raw counts)
    # ------------------------------------------------------------------ #
    original_libsize = X_raw.sum(axis=1)  # shape (n_cells,)

    # ------------------------------------------------------------------ #
    # 3.  √‑transform and per‑cell library normalisation (row‑sum = 1)
    # ------------------------------------------------------------------ #
    X_sqrt = _sqrt_transform(X_raw)                     # √(counts)
    sqrt_libsize = X_sqrt.sum(axis=1)                    # Σ √(counts) per cell
    X_norm = _row_normalise(X_sqrt, sqrt_libsize)       # each row now sums to 1
    if verbose:
        print("[magic_denoise] after √ & row‑normalisation – "
              f"min/mean/max row‑sums: {X_norm.sum(axis=1).min():.3f} / "
              f"{X_norm.sum(axis=1).mean():.3f} / {X_norm.sum(axis=1).max():.3f}")

    # ------------------------------------------------------------------ #
    # 4.  Build the affinity graph
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    # PCA dimension must not exceed gene count
    n_pca_use = n_pca if X_norm.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    if verbose:
        print("[magic_denoise] graph constructed – cells:", graph.n_vertices)

    # ------------------------------------------------------------------ #
    # 5.  Choose the matrix on which diffusion will be performed
    # ------------------------------------------------------------------ #
    if solver == "exact":
        data = graph.data                     # full‑dimensional matrix
    elif solver == "approximate":
        data = graph.data_nu                  # PCA‑projected matrix
    else:
        raise ValueError("solver must be 'exact' or 'approximate'")

    # Ensure we are working with a dense NumPy array for the dot products
    data = scprep.utils.toarray(data)

    # ------------------------------------------------------------------ #
    # 6.  Diffusion (t successive applications of the Markov operator)
    # ------------------------------------------------------------------ #
    diff_op = graph.diff_op                    # sparse row‑stochastic matrix
    for step in range(t):
        data = diff_op.dot(data)               # dense @ sparse is fast
        if verbose:
            print(f"[magic_denoise] diffusion step {step + 1}/{t} – "
                  f"row‑sum (first cell): {data[0].sum():.3f}")

    # ------------------------------------------------------------------ #
    # 7.  Inverse √‑transform (square) and restore the original library size
    # ------------------------------------------------------------------ #
    data = _inverse_sqrt_transform(data)       # square to undo √‑VST
    data = _row_rescale_to_target(data, original_libsize)

    # Clip possible tiny negative values caused by numerical noise
    np.maximum(data, 0, out=data)

    if verbose:
        print("[magic_denoise] finished – final matrix stats:",
              f"min={data.min():.3e}, max={data.max():.3e}, mean={data.mean():.3e}, "
              f"total sum={data.sum():.3e}")

    return data
