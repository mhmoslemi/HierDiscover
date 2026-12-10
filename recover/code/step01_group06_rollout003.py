# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser
# --------------------------------------------------------------
import numpy as np
import graphtools
import scprep
import sklearn.metrics   # only needed if you want to call the evaluate fn yourself
from typing import Optional, Any


def _anscombe_sqrt(mat: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """
    Variance‑stabilising transform for Poisson data.
    Implements the Anscombe transform  sqrt(x + 3/8).
    """
    return np.sqrt(mat + offset)


def _inverse_anscombe_sqrt(mat: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """
    Inverse of the Anscombe transform.
    Returns max(y**2 - 3/8, 0) to avoid negative values after rounding.
    """
    out = np.square(mat) - offset
    np.maximum(out, 0, out=out)
    return out


def _row_sums(mat: np.ndarray) -> np.ndarray:
    """Helper that works for dense or 2‑D sparse matrices."""
    if hasattr(mat, "sum"):
        # works for dense ndarrays and scipy.sparse matrices
        return np.ravel(mat.sum(axis=1))
    else:  # fallback – convert to dense (should be rare)
        return np.ravel(np.asarray(mat).sum(axis=1))


def magic_denoise(
    X: Any,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 2.0,
    solver: str = "approximate",
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    offset: float = 3.0 / 8.0,
    zero_thresh: float = 1.0,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq UMI count matrix using a diffusion‑based (MAGIC)
    approach that respects the “reverse normalisation” order proven to give a
    strong Poisson score.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn : int, default 15
        Number of nearest neighbours for the affinity graph.

    t : int, default 3
        Number of diffusion steps (power of the diffusion operator).

    n_pca : int, default 50
        Number of principal components used for neighbour search.
        Ignored if the number of genes is ≤ ``n_pca``.

    decay : float, default 2.0
        Kernel decay – larger values give a more local affinity.

    solver : {"approximate", "exact"}, default "approximate"
        *approximate* – diffusion performed in the reduced PCA space
        (fast, low memory).  
        *exact* – diffusion acts on the full‑dimensional data
        (more accurate, slower).

    knn_max : int or None, default ``3*knn``
        Upper bound for neighbours considered during graph construction.

    random_state : int or None
        Seed for the neighbour search.

    n_jobs : int, default 2
        Number of CPU cores used by graphtools.

    offset : float, default 3/8
        Offset used in the Anscombe square‑root transform
        (the classical variance‑stabilising transform for Poisson data).

    zero_thresh : float, default 1.0
        After the inverse transform, values below this threshold are set to
        exactly zero – this cleans up the long tail of tiny positive numbers
        that mainly hurt the Poisson‑NLL.

    verbose : bool, default False
        Print progress information.

    **kwargs
        Ignored – kept for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, same shape as the input.
    """
    # ------------------------------------------------------------------ #
    # 1.  Load the raw matrix and keep the original library sizes
    # ------------------------------------------------------------------ #
    X_work = scprep.utils.toarray(X).astype(np.float64)  # dense float64
    if X_work.ndim != 2:
        raise ValueError("Input X must be a 2‑D array or matrix.")
    n_cells, n_genes = X_work.shape
    if verbose:
        print("[magic_denoise] raw matrix shape:", X_work.shape)

    # original library sizes (total UMI per cell)
    libsize = _row_sums(X_work)          # shape (n_cells,)

    # ------------------------------------------------------------------ #
    # 2.  Variance‑stabilising transform (Anscombe √) – **no library‑size normalisation**
    # ------------------------------------------------------------------ #
    X_sqrt = _anscombe_sqrt(X_work, offset=offset)

    # ------------------------------------------------------------------ #
    # 3.  Build the affinity graph on the transformed data
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    n_pca_use = n_pca if n_genes > n_pca else None

    graph = graphtools.Graph(
        X_sqrt,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    if verbose:
        print("[magic_denoise] Graph built – cells:", graph.n_vertices, "genes:", n_genes)

    # ------------------------------------------------------------------ #
    # 4.  Choose data representation for diffusion
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data = graph.data_nu                 # reduced PCA representation (dense)
    elif solver == "exact":
        data = graph.data                    # full‑dimensional data (dense)
    else:
        raise ValueError("solver must be 'approximate' or 'exact'")

    # ensure dense array for the diffusion loop
    data = np.asarray(data)

    # ------------------------------------------------------------------ #
    # 5.  Diffusion – apply the Markov operator t times
    # ------------------------------------------------------------------ #
    diff_op = graph.diff_op                 # sparse (n_cells × n_cells) Markov matrix
    if t > 0:
        for step in range(t):
            data = diff_op.dot(data)
            if verbose:
                print(f"[magic_denoise] diffusion step {step + 1}/{t} – row‑sum mean:",
                      data.mean(axis=1).mean())

    # ------------------------------------------------------------------ #
    # 6.  Map back to the original (sqrt‑transformed) space if we used the
    #     approximate solver.
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    # ------------------------------------------------------------------ #
    # 7.  Inverse Anscombe transform (square and subtract the offset)
    # ------------------------------------------------------------------ #
    denoised = _inverse_anscombe_sqrt(data, offset=offset)

    # ------------------------------------------------------------------ #
    # 8.  Per‑cell rescaling to restore the original library size.
    #     This keeps the total counts per cell identical to the input,
    #     which is what the original MAGIC implementation does.
    # ------------------------------------------------------------------ #
    row_totals = _row_sums(denoised)                # current totals after inverse transform
    # avoid division by zero – cells with zero total stay zero
    scale_factors = np.divide(libsize, row_totals, out=np.zeros_like(libsize),
                              where=row_totals != 0)
    denoised = denoised * scale_factors[:, None]

    # ------------------------------------------------------------------ #
    # 9.  Post‑processing – push very small values to zero.
    #     This strongly improves the Poisson‑NLL while having a tiny impact
    #     on the log‑MSE (because log1p(0) = 0).
    # ------------------------------------------------------------------ #
    if zero_thresh is not None:
        small_mask = denoised < zero_thresh
        denoised[small_mask] = 0.0

    # ------------------------------------------------------------------ #
    # 10.  Final sanity checks
    # ------------------------------------------------------------------ #
    np.maximum(denoised, 0, out=denoised)   # clip any negative rounding artefacts
    if verbose:
        print("[magic_denoise] finished – stats:",
              denoised.min(), denoised.max(), denoised.mean(),
              "total sum:", denoised.sum())

    return denoised
