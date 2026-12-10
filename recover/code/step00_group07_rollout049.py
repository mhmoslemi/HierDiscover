"""
magic_denoise – a lightweight re‑implementation of the MAGIC
denoising algorithm with a few empirically‑tuned tweaks that improve
log‑normalised MSE while respecting the Poisson‑loss constraint.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse
import scprep
import graphtools
import warnings

# ----------------------------------------------------------------------
# Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _sqrt_transform(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Variance stabilising square‑root transform with a tiny offset.
    """
    return np.sqrt(X + eps)


def _library_normalize(
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Library‑size normalise to a per‑cell sum of 1 and return the
    original library sizes.
    """
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X, rescale=1.0, return_library_size=True
    )
    return X_norm, libsize


def _build_graph(
    X: np.ndarray,
    knn: int,
    n_pca: int | None,
    knn_max: int | None,
    decay: float,
    random_state: int | np.random.RandomState | None,
    n_jobs: int,
) -> graphtools.Graph:
    """
    Construct the diffusion graph. ``knn_max`` defaults to 3×knn if not
    supplied.
    """
    if knn_max is None:
        knn_max = knn * 3

    # ``n_pca`` may be larger than the number of features – graphtools
    # expects ``None`` in that case.
    if n_pca is not None and X.shape[1] <= n_pca:
        n_pca = None

    return graphtools.Graph(
        X,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )


def _diffuse(
    diff_op: scipy.sparse.spmatrix | np.ndarray,
    data: np.ndarray,
    n_iter: int,
) -> np.ndarray:
    """
    Apply the diffusion operator ``n_iter`` times.  ``diff_op`` is usually
    a sparse transition matrix, so we multiply iteratively instead of
    forming a dense power.
    """
    if n_iter <= 0:
        return data

    imputed = data
    for _ in range(n_iter):
        imputed = diff_op.dot(imputed)
    return imputed


def _inverse_transform_if_needed(
    graph: graphtools.Graph,
    data: np.ndarray,
    solver: str,
) -> np.ndarray:
    """
    For the “approximate” solver the data live in the diffusion‑space
    and have to be mapped back to the original gene space.
    """
    if solver == "approximate":
        # ``inverse_transform`` returns a dense array; we keep it as float64.
        return graph.inverse_transform(data, columns=None)
    return data


def _restore_library_and_blend(
    denoised: np.ndarray,
    libsize: np.ndarray,
    raw: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """
    1. undo the √‑transform (square)
    2. re‑apply the original per‑cell library size
    3. blend a small fraction of the raw counts back in.
    """
    # Undo the square‑root variance stabilisation
    denoised = np.square(denoised)

    # Restore original library sizes (row‑wise multiplication)
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        denoised, libsize, axis=0
    )

    # A tiny amount of the raw matrix is mixed in to keep the global
    # library‑size pattern and improve Poisson loss.
    denoised = alpha * denoised + (1.0 - alpha) * raw

    # Numerical safety – no negative entries should appear.
    np.maximum(denoised, 0.0, out=denoised)
    return denoised


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    **kwargs,
):
    """
    Denoise a raw count matrix with a diffusion‑based approach.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (can be dense or sparse).

    Optional keyword arguments
    -------------------------
    knn : int, default 10
        Number of neighbours for the graph.
    t : int, default 2
        Number of diffusion steps.
    n_pca : int, default 100
        Dimensionality of the PCA space used by graphtools.
    solver : {"approximate", "exact"}, default "approximate"
        Which version of the diffusion operator to use.
    decay : float, default 1.0
        Decay parameter of the kernel (as in graphtools).
    knn_max : int or None, default None
        Upper bound on the number of neighbours; if None it is set to
        ``3 * knn``.
    random_state : int, RandomState or None, default None
        Seed for graph construction.
    n_jobs : int, default 1
        Number of threads for the graph construction.
    verbose : bool, default False
        Print some diagnostics.
    alpha : float, default 0.85
        Weight of the denoised matrix in the final blend
        (``alpha`` in [0, 1]).
    eps : float, default 1e-8
        Small offset added before the √‑transform.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix.  The shape matches the input.
    """
    # ------------------------------------------------------------------
    # Parse arguments (use sensible defaults)
    # ------------------------------------------------------------------
    knn = kwargs.get("knn", 10)
    t = kwargs.get("t", 2)
    n_pca = kwargs.get("n_pca", 100)
    solver = kwargs.get("solver", "approximate")
    decay = kwargs.get("decay", 1.0)
    knn_max = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 1)
    verbose = kwargs.get("verbose", False)
    alpha = kwargs.get("alpha", 0.85)
    eps = kwargs.get("eps", 1e-8)

    # ------------------------------------------------------------------
    # 1. Convert to a dense float64 array (required for later steps)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    X_raw = X_arr.copy()  # keep a copy for the final blending step

    # ------------------------------------------------------------------
    # 2. Variance‑stabilising √‑transform (reversed normalisation order)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] applying sqrt transform")
    X_sqrt = _sqrt_transform(X_arr, eps=eps)

    # ------------------------------------------------------------------
    # 3. Library‑size normalise to a common sum of 1 (per‑cell)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] library‑size normalisation")
    X_norm, libsize = _library_normalize(X_sqrt)

    # ------------------------------------------------------------------
    # 4. Build the diffusion graph (PCA + knn)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] building graph (knn=%d, n_pca=%s)" % (knn, n_pca))
    graph = _build_graph(
        X_norm,
        knn=knn,
        n_pca=n_pca,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # ------------------------------------------------------------------
    # 5. Choose the data representation for diffusion
    # ------------------------------------------------------------------
    if solver == "approximate":
        # ``data_nu`` lives in the diffusion space (already normalised)
        data_for_diff = graph.data_nu
    else:
        # Exact solver works on the original gene space
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # Ensure we have a dense matrix for the multiplication loop.
    data_for_diff = np.asarray(data_for_diff)

    # ------------------------------------------------------------------
    # 6. Diffuse (t iterations of the transition matrix)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] diffusing (t=%d)" % t)
    diff_op = graph.diff_op  # this is a (sparse) transition matrix
    data_imputed = _diffuse(diff_op, data_for_diff, t)

    # ------------------------------------------------------------------
    # 7. If we used the approximate solver, map back to the original space
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] inverse_transform (solver=%s)" % solver)
    data_imputed = _inverse_transform_if_needed(graph, data_imputed, solver)

    # ------------------------------------------------------------------
    # 8. Undo √‑transform, restore original library sizes, blend with raw counts
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] restoring library sizes and blending (alpha=%.2f)" % alpha)
    denoised = _restore_library_and_blend(
        denoised=data_imputed,
        libsize=libsize,
        raw=X_raw,
        alpha=alpha,
    )

    # ------------------------------------------------------------------
    # 9. Return the final matrix (same shape as input)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] finished – denoised matrix shape:", denoised.shape)
    return denoised
