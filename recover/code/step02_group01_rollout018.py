# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoising (PBMC benchmark)
# ----------------------------------------------------------------------
#  Author:  <your‑name>
#  Date:    2026‑12‑10
#  License: MIT
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Optional


def _select_hvg(X_norm: np.ndarray, n_hvg: Optional[int]) -> np.ndarray:
    """
    Return column indices of the `n_hvg` most variable genes, measured as
    variance in the √‑library‑size‑normalised space.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑transformed data.
    n_hvg : int or None
        Number of HVGs to keep. ``None`` means “keep all”.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Fast O(g) variance computation
    variances = np.var(X_norm, axis=0)
    # argpartition returns the *n_hvg* largest values (unsorted)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(data: np.ndarray,
                  diff_op: sp.spmatrix,
                  n_iter: int) -> np.ndarray:
    """
    Apply a diffusion operator `n_iter` times to ``data``.
    The diffusion operator is row‑stochastic, so this is a simple random‑walk
    smoothing.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Matrix to be diffused (row‑wise).
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    n_iter : int
        Number of diffusion steps (defaults to ``t``).

    Returns
    -------
    np.ndarray
        Diffused matrix, same shape as ``data``.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _shrink_small_values_conditional(X: np.ndarray,
                                     beta: float,
                                     thresh: float = 1.0) -> np.ndarray:
    """
    Soft‑shrink values that lie in ``(0, thresh)`` while leaving larger values
    untouched.  The mapping is

        f(x) = x² / (x + β)    for 0 < x < thresh
        f(x) = x               otherwise

    Zero stays zero.

    This operation is useful for Poisson‐loss because it pushes noisy, very
    low values toward zero without affecting the bulk of the distribution.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength; larger → stronger compression.
    thresh : float, optional (default = 1.0)
        Upper bound for the values that are considered “small”.

    Returns
    -------
    np.ndarray
        Matrix with the same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    # Masks
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # Shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # Keep larger values unchanged
    out[large_mask] = X[large_mask]
    return out


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 30,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    n_hvg: int = 2000,
    beta_shrink: float = 0.2,
    shrink_thresh: float = 1.0,
    mix_original: float = 0.2,
    eps_sqrt: float = 1e-4,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with optional mixing of the original signal and aggressive shrinkage of
    tiny values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, default 10
        Number of nearest neighbours for the graph.
    t : int, default 2
        Diffusion power (how many times the transition matrix is applied).
    n_pca : int, default 30
        Dimensionality of the PCA subspace used by ``graphtools.Graph``.
        Set to ``None`` if the feature dimension is smaller.
    decay : float, default 1.0
        Decay factor for the Gaussian kernel in graph construction.
    knn_max : int or None
        Upper bound on neighbours examined during graph building.
        If ``None`` it is set to ``knn * 3``.
    random_state : int or None
        Random seed for reproducible neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by Graphtools.
    n_hvg : int, default 2000
        Number of highly‑variable genes to build the neighbourhood graph.
    beta_shrink : float, default 0.2
        Strength of the conditional shrinkage of very small values.
    shrink_thresh : float, default 1.0
        Upper bound for values that are considered “small’’.
    mix_original : float, default 0.2
        Fraction of the *raw* normalised √‑data that is mixed back into the
        diffused matrix (0 → pure diffusion, 1 → no diffusion).  Values in
        ``[0, 1]`` are accepted.
    eps_sqrt : float, default 1e‑4
        Small constant added inside the √‑transform to avoid exact zeros.
    verbose : bool, default False
        If True, prints basic progress messages.
    **kwargs :
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Basic preprocessing – √‑transform + library‑size normalisation
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # raw counts
    if verbose:
        print("[magic_denoise] raw matrix shape:", X_arr.shape)

    # √‑variance‑stabilising transform for Poisson data.
    # Adding a tiny epsilon prevents exactly zero entries from staying zero
    # after diffusion (they would never receive any signal).
    X_sqrt = np.sqrt(X_arr + eps_sqrt)

    # Normalise each cell to sum = 1 in √‑space.
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    if verbose:
        print("[magic_denoise] after √ + lib‑size norm – "
              "mean per‑cell sum ≈", np.mean(np.sum(X_norm, axis=1)))

    # ------------------------------------------------------------------
    # 2️⃣  Highly‑variable‑gene selection for graph construction
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "highly‑variable genes (out of", X_norm.shape[1], ")")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph (approximate Nystrom by default)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op          # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse the full normalised data (not only the HVGs)
    # ------------------------------------------------------------------
    if t > 0:
        diffused = _diffuse_data(X_norm, diff_op, t)
    else:
        diffused = X_norm.copy()

    # ------------------------------------------------------------------
    # 5️⃣  Optional mixing of the original signal (helps MSE)
    # ------------------------------------------------------------------
    mix_original = float(mix_original)
    if not (0.0 <= mix_original <= 1.0):
        raise ValueError("mix_original must be in [0, 1]")

    # Linear blend between raw and diffused sqrt‑space matrices.
    # ``mix_original = 0`` → pure diffusion (original behaviour)
    # ``mix_original = 1`` → no diffusion at all.
    combined_norm = (1.0 - mix_original) * diffused + mix_original * X_norm

    # ------------------------------------------------------------------
    # 6️⃣  Inverse √‑transform and restore the original library scaling
    # ------------------------------------------------------------------
    # Multiply back the per‑cell sqrt‑library size, then square to obtain
    # count‑scale values (up to a constant factor).
    sqrt_est = combined_norm * libsize_sqrt[:, np.newaxis]
    counts_est = np.square(sqrt_est)

    # ------------------------------------------------------------------
    # 7️⃣  Conditional shrinkage of very small values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(beta = {}, thresh = {})".format(beta_shrink,
                                                    shrink_thresh))
        counts_est = _shrink_small_values_conditional(
            counts_est, beta_shrink, shrink_thresh
        )

    # ------------------------------------------------------------------
    # 8️⃣  Numerical safety – clip possible negatives due to rounding
    # ------------------------------------------------------------------
    np.maximum(counts_est, 0, out=counts_est)

    if verbose:
        print("[magic_denoise] finished – denoised matrix shape:",
              counts_est.shape)

    # ------------------------------------------------------------------
    # 9️⃣  Return a dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return counts_est
