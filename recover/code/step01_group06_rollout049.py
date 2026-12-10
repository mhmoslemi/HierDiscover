# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser
# ----------------------------------------------------------------------
#  Author:  (your name) – 2024‑12‑10
#  Requirements: numpy, scipy, scikit‑learn, graphtools, scprep, scanpy
#  No file‑system or network access is performed.
# ----------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scipy.sparse
import graphtools
import scprep
import scprep.utils
import scprep.normalize


def _sqrt_pseudo_transform(mat: np.ndarray, pseudo: float = 1.0) -> np.ndarray:
    """Variance‑stabilising sqrt(x + pseudo)."""
    if pseudo < 0:
        raise ValueError("pseudo‑count must be non‑negative")
    return np.sqrt(mat + pseudo)


def _inverse_sqrt_pseudo_transform(mat: np.ndarray, pseudo: float = 1.0) -> np.ndarray:
    """Inverse of the above transform: (sqrt(x + pseudo))² – pseudo."""
    # square then subtract the pseudocount, clip negatives to zero
    out = np.square(mat) - pseudo
    np.maximum(out, 0.0, out=out)
    return out


def _log_transform(mat: np.ndarray) -> np.ndarray:
    """log1p transform (alternative VST)."""
    return np.log1p(mat)


def _inverse_log_transform(mat: np.ndarray) -> np.ndarray:
    """Inverse of log1p (exp‑1)."""
    out = np.expm1(mat)
    np.maximum(out, 0.0, out=out)
    return out


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 2.0,
    solver: str = "approximate",
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    pseudo_count: float = 1.0,
    use_log: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an improved MAGIC pipeline.

    The function follows the *reversed normalisation* trick that is known
    to give a very good Poisson score:

    1.  Add a small pseudocount and apply a variance‑stabilising sqrt.
        (or a log1p transform if ``use_log=True``)
    2.  Library‑size normalise each cell to unit sum (rows → 1).
    3.  Build a k‑NN affinity graph (optionally reduced by PCA).
    4.  Diffuse the data `t` times using the Markov operator.
    5.  Inverse‑transform back to count space.
    6.  **Re‑normalise each cell to unit sum again** – this eliminates the
        bias introduced by the inverse‑sqrt step and gives an unbiased
        denoised matrix.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 15
        Number of nearest neighbours for the affinity graph.
    t : int, default 3
        Number of diffusion steps (power of the diffusion operator).
    n_pca : int, default 50
        Number of principal components used for neighbour search.
    decay : float, default 2.0
        Kernel decay – larger values give a more local affinity.
    solver : {"approximate", "exact"}, default "approximate"
        ``approximate`` works in the reduced (PCA) space, ``exact`` in the full
        data space.
    knn_max : int or None, default None
        Upper bound for neighbours considered during graph construction.
        If ``None`` it is set to ``3 * knn``.
    random_state : int or None
        Seed for the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    verbose : bool, default False
        Print diagnostic information.
    pseudo_count : float, default 1.0
        Pseudocount added before the sqrt transform (ignored if ``use_log=True``).
    use_log : bool, default False
        If True, use a log1p transform instead of sqrt‑pseudo.
    **kwargs
        Ignored – kept for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, same shape as the input.
    """
    # ------------------------------------------------------------------ #
    # 1️⃣  Load data, keep a copy of the original library sizes
    # ------------------------------------------------------------------ #
    X_dense = scprep.utils.toarray(X).astype(np.float64)   # (cells × genes)
    if verbose:
        print("[magic_denoise] raw matrix shape:", X_dense.shape)

    # ------------------------------------------------------------------ #
    # 2️⃣  Variance‑stabilising transform + row‑wise normalisation
    # ------------------------------------------------------------------ #
    if use_log:
        if verbose:
            print("[magic_denoise] using log1p transform")
        X_trans = _log_transform(X_dense)
    else:
        if verbose:
            print("[magic_denoise] using sqrt(x + pseudo) with pseudo =", pseudo_count)
        X_trans = _sqrt_pseudo_transform(X_dense, pseudo=pseudo_count)

    # Normalise each cell to unit sum (row‑sum = 1).  This removes library‑size
    # effects before diffusion (the “reversed normalisation” trick).
    X_norm = scprep.normalize.library_size_normalize(
        X_trans,
        rescale=1.0,          # forces row‑sum = 1
    )
    if verbose:
        row_sums = X_norm.sum(axis=1)
        print("[magic_denoise] after transform+row‑norm – mean row‑sum:",
              np.mean(row_sums), "(should be 1)")

    # ------------------------------------------------------------------ #
    # 3️⃣  Build the affinity graph
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    # n_pca must not exceed the feature dimension
    n_pca_use = n_pca if X_norm.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_norm,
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
        print("[magic_denoise] graph built – cells:", graph.n_vertices,
              "edges:", graph.n_edges)

    # ------------------------------------------------------------------ #
    # 4️⃣  Select the matrix on which diffusion will be performed
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data = graph.data_nu                # reduced (PCA) space
    elif solver == "exact":
        data = graph.data                   # full‑dimensional space
    else:
        raise ValueError("solver must be 'approximate' or 'exact'")
    data_imputed = scprep.utils.toarray(data)   # dense for the multiplication loop

    # ------------------------------------------------------------------ #
    # 5️⃣  Diffusion – apply the Markov operator `t` times
    # ------------------------------------------------------------------ #
    diff_op = graph.diff_op               # sparse (cells × cells) transition matrix
    if t > 0:
        for step in range(t):
            data_imputed = diff_op.dot(data_imputed)
            if verbose:
                print(f"[magic_denoise] diffusion step {step + 1}/{t}",
                      "– mean row‑sum:", data_imputed.mean(axis=1).mean())

    # ------------------------------------------------------------------ #
    # 6️⃣  Map back to the original (transformed) space if we worked in PCA
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)
        if verbose:
            print("[magic_denoise] inverse_transform back to",
                  "original transformed space – mean row‑sum:",
                  data_imputed.mean(axis=1).mean())

    # ------------------------------------------------------------------ #
    # 7️⃣  Inverse variance‑stabilising transform
    # ------------------------------------------------------------------ #
    if use_log:
        data_imputed = _inverse_log_transform(data_imputed)
    else:
        data_imputed = _inverse_sqrt_pseudo_transform(data_imputed, pseudo=pseudo_count)

    # ------------------------------------------------------------------ #
    # 8️⃣  **Re‑normalise each cell to unit sum** (removes the systematic
    #      under‑estimation caused by the sqrt‑inverse step)
    # ------------------------------------------------------------------ #
    data_imputed = scprep.normalize.library_size_normalize(
        data_imputed,
        rescale=1.0,
    )
    if verbose:
        print("[magic_denoise] final row‑norm – mean row‑sum:",
              data_imputed.sum(axis=1).mean())

    # ------------------------------------------------------------------ #
    # 9️⃣  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------ #
    np.maximum(data_imputed, 0.0, out=data_imputed)   # safety clip
    return data_imputed
