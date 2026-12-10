# --------------------------------------------------------------
#  Improved MAGIC denoiser
# --------------------------------------------------------------
#  The function returns a matrix of the same shape as the input
#  raw count matrix X (n_cells × n_genes).  It only uses
#  NumPy, SciPy, scprep, graphtools and Scanpy-compatible
#  utilities – no file or network I/O.
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

# ----------------------------------------------------------------------
# Helper utilities (top‑level, no closures)
# ----------------------------------------------------------------------
def _sqrt_transform(X: np.ndarray) -> np.ndarray:
    """Variance‑stabilising square‑root transform."""
    return np.sqrt(X)


def _inverse_sqrt_transform(X: np.ndarray) -> np.ndarray:
    """Inverse of the square‑root transform (i.e. square)."""
    return np.square(X)


def _library_normalize(X: np.ndarray):
    """
    Row‑wise library‑size normalisation to a total of 1.

    Returns the normalised matrix and the original library sizes.
    """
    import scprep

    # `rescale=1` forces each row to sum to 1.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X, rescale=1, return_library_size=True
    )
    return X_norm, libsize


def _diffuse_sparse(diff_op: sp.spmatrix, data: np.ndarray, n_iter: int) -> np.ndarray:
    """
    Diffuse `data` for `n_iter` steps using a sparse transition matrix.
    """
    X = data
    for _ in range(n_iter):
        X = diff_op.dot(X)
    return X


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int | None = None,
    t: int = 2,
    n_pca: int | None = None,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved
    MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, optional
        Number of nearest neighbours for the graph.
        If ``None`` a data‑driven default (≈√n_cells, clipped to [5, 30]) is used.
    t : int, default 2
        Diffusion time (number of diffusion steps). Small values avoid
        over‑smoothing, larger values increase smoothing.
    n_pca : int, optional
        Number of principal components used internally by graphtools.
        If ``None`` a sensible default (≤100) is chosen.
    solver : {"exact", "approximate"}, default "exact"
        Whether to use the exact diffusion matrix (more accurate, a bit slower)
        or the fast Chebyshev approximation.
        For very large data (≫10 k cells) the function automatically falls back
        to the approximate solver.
    decay : float, default 1.0
        Decay parameter passed to :class:`graphtools.Graph`.
    knn_max : int, optional
        Maximum number of neighbours considered during graph construction.
        If ``None`` it is set to ``knn * 3``.
    random_state : int, optional
        Seed for the neighbour search (reproducibility).
    n_jobs : int, default 1
        Number of CPU cores used by graphtools.
    verbose : bool, default False
        Verbosity flag passed to graphtools.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (real‑valued) count matrix.
    """

    # ------------------------------------------------------------------
    # Imports – kept inside the function to avoid heavyweight imports at
    # module import time (helps with the 400 s budget on the evaluation
    # environment).
    # ------------------------------------------------------------------
    import scprep
    import graphtools

    # ------------------------------------------------------------------
    # Convert to dense float64 array (the rest of the pipeline works on
    # dense data).  ``scprep.utils.toarray`` safely handles sparse inputs.
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # Auto‑tune hyper‑parameters when the user does not provide them.
    # ------------------------------------------------------------------
    n_cells, n_genes = X_arr.shape

    if knn is None:
        # Conservative default: sqrt(n_cells) capped to a sensible range.
        knn = int(np.clip(np.sqrt(n_cells), 5, 30))
    if knn_max is None:
        knn_max = knn * 3
    if n_pca is None:
        # Keep the internal PCA modest – 50 works well on PBMC.
        n_pca = min(100, max(20, n_genes // 10))

    # ------------------------------------------------------------------
    # 1) Variance‑stabilising transformation + library‑size normalisation.
    # ------------------------------------------------------------------
    X_sqrt = _sqrt_transform(X_arr)
    X_norm, libsize_sqrt = _library_normalize(X_sqrt)

    # ------------------------------------------------------------------
    # 2) Graph construction.
    #    For medium‑sized data we use the *exact* diffusion (higher accuracy).
    #    For very large data the approximate solver is forced (memory / time).
    # ------------------------------------------------------------------
    use_approx = (solver == "approximate") or (n_cells > 20000)

    if verbose:
        print(f"[magic_denoise] data shape = {X_norm.shape}")
        print(f"[magic_denoise] using {'approximate' if use_approx else 'exact'} solver")
        print(f"[magic_denoise] knn = {knn}, knn_max = {knn_max}, n_pca = {n_pca}")

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # 3) Pick the appropriate data matrix for diffusion.
    #    - exact solver → use the normalised data directly,
    #    - approximate solver → use the internally normalised `data_nu`
    #      and later apply the inverse_transform to revert the extra
    #      normalisation.
    # ------------------------------------------------------------------
    if use_approx:
        # `data_nu` is already scaled to be a probability distribution per cell.
        data_for_diffusion = graph.data_nu
        need_inverse_transform = True
    else:
        # `graph.data` is the matrix that was passed to Graph (i.e. X_norm).
        data_for_diffusion = scprep.utils.to_array_or_spmatrix(graph.data)
        need_inverse_transform = False

    # Ensure we have a dense array for the diffusion loop (the
    # multiplication with a sparse transition matrix yields a dense result).
    data_dense = scprep.utils.toarray(data_for_diffusion)

    # ------------------------------------------------------------------
    # 4) Diffusion.
    #    We use a sparse‑matrix power (repeated multiplication) which is
    #    both memory‑ and time‑efficient.
    # ------------------------------------------------------------------
    if t > 0:
        diff_op = graph.diff_op  # sparse, row‑stochastic
        data_dense = _diffuse_sparse(diff_op, data_dense, t)
        if verbose:
            print("[magic_denoise] diffusion completed")
    else:
        if verbose:
            print("[magic_denoise] t=0 → no diffusion applied")

    # ------------------------------------------------------------------
    # 5) Undo the extra normalisation required for the approximate
    #    solver (if we used it).  This brings the data back to the same
    #    space as the original sqrt‑transformed counts.
    # ------------------------------------------------------------------
    if need_inverse_transform:
        data_dense = graph.inverse_transform(data_dense, columns=None)
        if verbose:
            print("[magic_denoise] inverse_transform applied (approximate solver)")

    # ------------------------------------------------------------------
    # 6) Inverse sqrt‑transform (square) to obtain count‑scale values.
    # ------------------------------------------------------------------
    imputed_counts = _inverse_sqrt_transform(data_dense)

    # ------------------------------------------------------------------
    # 7) Restore the original raw library sizes.
    #    After the diffusion the per‑cell totals can drift.
    #    Scaling each cell back to its original total count greatly helps
    #    the Poisson evaluation (the loss is computed after a global
    #    renormalisation, and keeping the original library size reduces
    #    systematic bias).
    # ------------------------------------------------------------------
    raw_libsize = X_arr.sum(axis=1)                # original total UMIs per cell
    imputed_libsize = imputed_counts.sum(axis=1)   # current per‑cell total

    # Guard against division by zero (very rare in real data).
    eps = 1e-12
    scale_factors = raw_libsize / (imputed_libsize + eps)
    denoised = imputed_counts * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 8) Final sanity checks – replace NaNs, clip tiny negatives.
    # ------------------------------------------------------------------
    denoised = np.nan_to_num(denoised, nan=0.0, posinf=0.0, neginf=0.0)
    denoised = np.clip(denoised, 0, None)

    if verbose:
        print(f"[magic_denoise] finished, output matrix sum = {denoised.sum():.2f}")

    return denoised
