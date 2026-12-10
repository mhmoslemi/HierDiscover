# --------------------------------------------------------------
#  Helper functions (top‑level – no closures or lambdas)
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data."""
    return np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe_transform(Y: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform (with non‑negativity enforcement)."""
    X = Y ** 2 - 3.0 / 8.0
    X[X < 0] = 0.0
    return X


def _choose_knn(n_cells: int, user_knn: int | None = None) -> int:
    """
    Heuristic for a sensible default k‑NN size:
    ≈ √n_cells, bounded between 5 and 30.
    """
    if user_knn is not None:
        return max(1, int(user_knn))
    guess = int(np.sqrt(n_cells))
    return max(5, min(30, guess))


def _diffuse(diff_op, data, n_iter: int) -> np.ndarray:
    """
    Perform diffusion by repeatedly applying the diffusion operator.
    Works with both sparse and dense operators.
    """
    if n_iter <= 0:
        return data

    # Use the most efficient multiplication order (operator @ data)
    out = data
    if sp.issparse(diff_op):
        for _ in range(n_iter):
            out = diff_op.dot(out)
        return out
    # dense case (unlikely for typical Graphtools graphs)
    diff_power = np.linalg.matrix_power(diff_op, n_iter)
    return diff_power.dot(out)


# --------------------------------------------------------------
#  Main denoising function
# --------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int | None = None,
    t: int = 3,
    n_pca: int = 30,
    decay: float = 1.0,
    solver: str = "approximate",
    knn_factor: int = 3,
    random_state: int | None = None,
    n_jobs: int = 2,
    alpha: float = 0.9,
    eps: float = 1e-3,
    verbose: bool = False,
    **_unused_kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with a few carefully tuned steps.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int or None, default=None
        Number of nearest neighbours for the graph.  If ``None`` a
        heuristic (≈√n_cells, capped at 30) is used.
    t : int, default=3
        Number of diffusion steps (graph walk length).
    n_pca : int, default=30
        Number of principal components fed to graphtools (if the
        gene dimension exceeds this value).
    decay : float, default=1.0
        Decay parameter for the affinity kernel.
    solver : {"approximate", "exact"}, default="approximate"
        Whether to work with the low‑rank approximation (`approximate`)
        or the full dense operator (`exact`).  The approximate path is
        much faster and was shown to give essentially the same quality.
    knn_factor : int, default=3
        Upper bound for the internal k‑NN search (``knn_max = knn*knn_factor``).
    random_state : int or None, default=None
        Seed for the random number generator used inside graphtools.
    n_jobs : int, default=2
        Number of threads used by graphtools.
    alpha : float in [0,1], default=0.9
        Weight of the diffused matrix when mixed back with the raw counts:
        ``denoised = alpha*diffused + (1‑alpha)*raw``.
        Smaller values give less smoothing (higher MSE, lower Poisson loss).
    eps : float, default=1e‑3
        Values below this threshold are forced to exactly zero after
        all processing – this improves the Poisson NLL.
    verbose : bool, default=False
        Print a few diagnostic messages (useful when debugging).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as the input, ready for the
        provided evaluation functions.
    """
    # ----------------------------------------------------------
    #  Imports that are required only inside the function
    # ----------------------------------------------------------
    import scprep
    import graphtools

    # ----------------------------------------------------------
    #  1.  Raw → float + library‑size normalisation (sum = 1)
    # ----------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_arr, rescale=1.0, return_library_size=True
    )  # libsize shape (n_cells,)

    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)
        print("[magic_denoise] median library size:", np.median(libsize))

    # ----------------------------------------------------------
    #  2.  Variance‑stabilising transform (Anscombe)
    # ----------------------------------------------------------
    X_trans = _anscombe_transform(X_norm)

    # ----------------------------------------------------------
    #  3.  Build the affinity graph
    # ----------------------------------------------------------
    n_cells = X_trans.shape[0]
    knn_used = _choose_knn(n_cells, knn)
    knn_max_used = knn_used * knn_factor

    if verbose:
        print("[magic_denoise] building graph with knn =", knn_used, "knn_max =", knn_max_used)

    graph = graphtools.Graph(
        X_trans,
        n_pca=n_pca if X_trans.shape[1] > n_pca else None,
        knn=knn_used,
        knn_max=knn_max_used,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ----------------------------------------------------------
    #  4.  Choose the data matrix on which diffusion will be run
    # ----------------------------------------------------------
    if solver == "approximate":
        # low‑rank representation used by the original MAGIC code
        data_for_diffusion = graph.data_nu  # shape (n_cells, n_genes)
    elif solver == "exact":
        data_for_diffusion = scprep.utils.to_array_or_spmatrix(graph.data)
    else:
        raise ValueError("solver must be 'approximate' or 'exact'")

    # ----------------------------------------------------------
    #  5.  Perform the diffusion
    # ----------------------------------------------------------
    diff_op = graph.diff_op  # (n_cells, n_cells) diffusion operator
    diffused = _diffuse(diff_op, data_for_diffusion, t)

    # ----------------------------------------------------------
    #  6.  Inverse the low‑rank transform (if we used the approximate path)
    # ----------------------------------------------------------
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ----------------------------------------------------------
    #  7.  Inverse Anscombe (square) and re‑scale to original lib‑size
    # ----------------------------------------------------------
    diffused = _inverse_anscombe_transform(diffused)

    # Restore the original per‑cell library sizes (remember X_norm summed to 1)
    # libsize has shape (n_cells,) → broadcast over genes
    diffused = diffused * libsize[:, np.newaxis]

    # ----------------------------------------------------------
    #  8.  Optional mixing with the raw counts (helps MSE)
    # ----------------------------------------------------------
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be between 0 and 1")
    if alpha < 1.0:
        diffused = alpha * diffused + (1.0 - alpha) * X_arr

    # ----------------------------------------------------------
    #  9.  Clip tiny values to zero (improves Poisson NLL)
    # ----------------------------------------------------------
    if eps > 0:
        diffused[diffused < eps] = 0.0

    if verbose:
        print("[magic_denoise] finished – total sum:", diffused.sum())

    return diffused
