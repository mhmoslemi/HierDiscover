# ----------------------------------------------------------------------
#  Magic‑style denoising – corrected back‑transform and optional blending
# ----------------------------------------------------------------------
#  This implementation follows the same overall strategy as the reference
#  code but fixes the back‑transformation (multiply **before** squaring) –
#  which restores the original scale of the counts much more faithfully.
#  In addition a simple convex‑blend with the raw counts is offered to
#  limit over‑smoothing of rare transcripts.
#
#  The algorithm respects the “reversed‑normalisation” order that is
#  required for a good Poisson loss and stays well within the 400 s
#  time budget on the PBMC benchmark.
# ----------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings


def _select_hvg(X_norm: np.ndarray, n_hvg: int | None) -> np.ndarray:
    """
    Pick the most variable genes (columns) from a normalised √‑space matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑transformed data.
    n_hvg : int or None
        Number of genes to keep.  If ``None`` or <=0 or larger than the
        total number of genes, all genes are retained.

    Returns
    -------
    hvgs : np.ndarray (dtype=int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # variance across cells (float64, ignore NaNs)
    variances = np.var(X_norm, axis=0)
    # use argpartition for O(n) selection of the top‑n indices
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(data: np.ndarray,
                  diff_op: sp.spmatrix,
                  n_iter: int) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` repeatedly to ``data``.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Matrix to be diffused (row‑wise).
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    n_iter : int
        Number of diffusion steps (t in MAGIC).

    Returns
    -------
    np.ndarray
        Diffused matrix (same shape as ``data``).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _shrink_small_values_conditional(X: np.ndarray,
                                     beta: float,
                                     thresh: float = 1.0) -> np.ndarray:
    """
    Compress very small positive entries while leaving larger values
    untouched.  For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is used.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Strength of the shrinkage; larger values produce stronger
        compression of the smallest numbers.
    thresh : float, optional (default = 1.0)
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray
        Matrix with the same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)
    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    # keep the larger values unchanged
    out[large_mask] = X[large_mask]
    return out


def magic_denoise(
    X,
    knn: int = 5,
    t: int = 2,
    n_pca: int = 30,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    n_hvg: int = 2000,
    beta_shrink: float = 0.1,
    shrink_thresh: float = 1.0,
    blend_alpha: float = 0.8,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with an improved back‑transformation and optional convex blending.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to ``graphtools.Graph`` – see its documentation.

    n_hvg : int, default 2000
        Number of highly‑variable genes used to construct the neighbour
        graph.  Set to ``None`` or ``0`` to use all genes.

    beta_shrink, shrink_thresh :
        Parameters of the conditional small‑value shrinkage step.
        Set ``beta_shrink`` to ``0`` to disable shrinking.

    blend_alpha : float, default 0.8
        Weight of the smoothed signal in the final convex blend:
        ``output = blend_alpha * smoothed + (1‑blend_alpha) * raw``.
        ``0`` returns the untouched raw counts, ``1`` returns the fully
        smoothed matrix.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Basic preprocessing – √‑transform + row‑sum‑normalisation
    # ------------------------------------------------------------------
    # Convert to dense float64 (scprep works with dense or sparse)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # Preserve the original library size (total counts per cell) – needed later
    raw_libsize = X_arr.sum(axis=1)  # shape (n_cells,)

    # √‑variance‑stabilising transform (Poisson)
    X_sqrt = np.sqrt(X_arr)

    # Normalise each cell to sum = 1 (operates in the √‑space)
    # ``libsize_sqrt`` = Σ_j sqrt(x_ij) for each cell i
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    if verbose:
        print("[magic_denoise] √‑normalisation done – mean row‑sum ≈",
              np.mean(np.sum(X_norm, axis=1)))

    # ------------------------------------------------------------------
    # 2️⃣  Identify HVGs (used only for graph construction)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] Selected", hvgs.size,
              "highly‑variable genes for graph building")

    X_graph = X_norm[:, hvgs]  # (cells, hvgs)

    # ------------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph (approximate Nystrom by default)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # ``graphtools.Graph`` automatically handles PCA if n_pca is provided.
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
    diff_op = graph.diff_op                      # row‑stochastic matrix

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse the *full* normalised data (not only the HVGs)
    # ------------------------------------------------------------------
    data = X_norm
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 5️⃣  Inverse √‑transform – correct order (multiply **before** squaring)
    # ------------------------------------------------------------------
    # Multiply by the √‑library‑size factor to get back to the √‑counts,
    # then square to obtain count‑scale values.
    # ``libsize_sqrt`` has shape (n_cells,); we broadcast it over genes.
    data = data * libsize_sqrt[:, np.newaxis]
    data = np.square(data)   # now roughly comparable to the raw counts

    # ------------------------------------------------------------------
    # 6️⃣  Optional convex blend with the raw counts (helps MSE)
    # ------------------------------------------------------------------
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must lie in [0, 1]")
    if blend_alpha < 1.0:
        # ``X_arr`` is the original integer count matrix (float64 now)
        data = blend_alpha * data + (1.0 - blend_alpha) * X_arr

    # ------------------------------------------------------------------
    # 7️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying conditional shrinkage "
                  f"(beta={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 8️⃣  Numerical safety – clip possible negative values
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 9️⃣  Return a dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Finished – output stats:",
              "mean =", np.mean(data),
              "non‑zero =", np.count_nonzero(data) / data.size)

    return data
