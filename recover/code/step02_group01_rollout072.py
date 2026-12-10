# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoising (PBMC benchmark)
# ----------------------------------------------------------------------
#  Author:  your‑name (ChatGPT)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  This file implements `magic_denoise` together with a few small
#  helper functions.  All helpers are defined at top level, never as
#  closures or lambdas, as required by the competition rules.
# ----------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Optional, Tuple, Iterable


# ----------------------------------------------------------------------
# 1️⃣  Helper: dispersion based highly‑variable‑gene selection
# ----------------------------------------------------------------------
def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: Optional[int] = None,
) -> np.ndarray:
    """
    Select the `n_hvg` most variable genes using variance‑to‑mean
    dispersion (the classic Seurat‑style metric).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (the VST‑space, e.g. √‑ or Anscombe‑transformed).
    n_hvg : int or None
        Number of genes to keep.  If ``None`` or ``0`` or larger than the
        total number of genes, all genes are returned.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Indices of the selected genes.
    """
    n_genes = X_norm.shape[1]
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.arange(n_genes, dtype=np.int64)

    # mean and variance across cells (float64, ignore NaNs)
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # dispersion = variance / mean (add epsilon to avoid divide‑by‑0)
    dispersion = gene_vars / (gene_means + 1e-12)

    # retrieve the top‑n indices – argpartition is O(n)
    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs.astype(np.int64)


# ----------------------------------------------------------------------
# 2️⃣  Helper: diffusion core (re‑used for the “t+1” step)
# ----------------------------------------------------------------------
def _diffuse_data(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
) -> np.ndarray:
    """
    Apply the diffusion operator `diff_op` exactly `n_iter` times.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Matrix to diffuse – rows are cells.
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix (as returned by ``graphtools.Graph``).
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Diffused matrix (same shape as ``data``).
    """
    out = data
    for _ in range(n_iter):
        out = diff_op.dot(out)
    return out


# ----------------------------------------------------------------------
# 3️⃣  Helper: soft‑compression of small positive numbers
# ----------------------------------------------------------------------
def _shrink_small_values(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """
    A smooth, monotonic shrinkage that compresses values in ``(0, thresh)``.
    For ``x > 0`` and ``x < thresh`` the mapping

        x → x / (1 + β / x)

    is applied; for larger values the identity is kept.  Zero stays zero.

    This function is vectorised and works in‑place on a copy.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Strength of the compression – larger values increase the
        shrinkage of very small numbers.
    thresh : float, optional (default = 1.0)
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray
        Matrix with the same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    # Masks for the three regimes
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)
    # compress the small values
    x_small = X[small_mask]
    out[small_mask] = x_small / (1.0 + beta / x_small)

    # keep the larger positive values unchanged
    out[large_mask] = X[large_mask]
    # zeros remain zero
    return out


# ----------------------------------------------------------------------
# 4️⃣  Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: Optional[int] = None,
    t: int = 2,
    n_pca: Optional[int] = 30,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    n_hvg: Optional[int] = 2000,
    beta_shrink: float = 0.1,
    shrink_thresh: float = 1.0,
    use_anscombe: bool = False,
    combine_diffusion: bool = True,
    combine_alpha: float = 0.5,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion
    that respects the “reversed normalisation” order proven to give a
    high Poisson score.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, optional
        Number of nearest neighbours for the graph.  If ``None`` an
        adaptive value (≈ √ n_cells, limited to [5, 15]) is used.
    t : int, default 2
        Number of diffusion steps (baseline).  When ``combine_diffusion``
        is ``True`` a weighted average of the ``t`` and ``t+1`` steps
        is returned.
    n_pca : int or None, default 30
        Dimensionality of the PCA subspace used by ``graphtools.Graph``.
        If the feature dimension is smaller, ``None`` is passed.
    decay : float, default 1.0
        Decay factor for the Gaussian kernel in graph construction.
    knn_max : int or None, default ``knn*3``
        Upper bound on the neighbours examined during graph building.
    random_state : int or None, optional
        Seed for reproducible neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    n_hvg : int or None, default 2000
        Number of highly‑variable genes (by dispersion) used to build the
        neighbourhood graph.  Set to ``None`` or ``0`` to use all genes.
    beta_shrink : float, default 0.1
        Strength of the small‑value shrinkage.  Set to 0 to disable
        the step completely.
    shrink_thresh : float, default 1.0
        Upper bound for values that are considered “small’’ for the
        shrinkage function.
    use_anscombe : bool, default False
        If ``True`` apply the Anscombe variance‑stabilising transform
        (2·√(x+3/8)) instead of the simple square‑root.
    combine_diffusion : bool, default True
        Return a weighted combination of the ``t``‑step and the
        ``(t+1)``‑step diffusion.  This often reduces over‑smoothing.
    combine_alpha : float, default 0.5
        Weight for the ``t``‑step diffusion when ``combine_diffusion`` is
        active (0 ≤ α ≤ 1).  ``α=0.5`` gives an even blend.
    verbose : bool, default False
        If True, prints basic progress messages.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity / conversion
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense, float64
    n_cells, n_genes = X_arr.shape

    if verbose:
        print("[magic_denoise] raw matrix:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (VST)
    # ------------------------------------------------------------------
    if use_anscombe:
        # Anscombe: y = 2 * sqrt(x + 3/8)
        X_vst = 2.0 * np.sqrt(X_arr + 3.0 / 8.0)
        if verbose:
            print("[magic_denoise] applied Anscombe VST")
    else:
        # Simple square‑root VST
        X_vst = np.sqrt(X_arr)
        if verbose:
            print("[magic_denoise] applied sqrt VST")

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in VST‑space (row‑sum = 1)
    # ------------------------------------------------------------------
    # scprep returns (normalised, libsize).  We set rescale=1.0 to obtain
    # per‑cell sums exactly 1.0.
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )
    # libsize_vst is a 1‑D array of shape (n_cells,)
    libsize_vst = libsize_vst.astype(np.float64, copy=False)

    if verbose:
        print("[magic_denoise] VST‑normalised – mean per‑cell sum ≈",
              np.mean(np.sum(X_norm, axis=1)))

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene (HVG) selection (dispersion based)
    # ------------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "highly‑variable genes")

    X_graph = X_norm[:, hvgs]  # data used for graph construction

    # ------------------------------------------------------------------
    # 4️⃣  Adaptive neighbourhood size
    # ------------------------------------------------------------------
    if knn is None:
        # heuristic – grows sub‑linearly with dataset size, capped
        knn = max(5, min(15, int(np.sqrt(n_cells))))
    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print("[magic_denoise] k‑NN parameters → knn:", knn,
              "knn_max:", knn_max)

    # ------------------------------------------------------------------
    # 5️⃣  Build the k‑NN graph on HVGs (with optional PCA)
    # ------------------------------------------------------------------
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
        metric="euclidean",          # Euclidean works well after VST + lib‑size norm
    )
    diff_op = graph.diff_op  # row‑stochastic sparse matrix

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised matrix
    # ------------------------------------------------------------------
    if t <= 0:
        diffused = X_norm.copy()
    else:
        # t‑step diffusion
        diff_t = _diffuse_data(X_norm, diff_op, t)

        if combine_diffusion:
            # one extra diffusion step
            diff_t_plus = diff_op.dot(diff_t)
            diffused = combine_alpha * diff_t + (1.0 - combine_alpha) * diff_t_plus
            if verbose:
                print("[magic_denoise] blended diffusion (t =", t,
                      "+ t+1) with α =", combine_alpha)
        else:
            diffused = diff_t

    # ------------------------------------------------------------------
    # 7️⃣  Inverse VST & restore original library scaling
    # ------------------------------------------------------------------
    # Multiply back the VST‑library size (per‑cell) to obtain values in
    # the transformed space (sqrt‑ or Anscombe‑scale).
    # The operation is a simple broadcasting multiplication.
    transformed_hat = scprep.utils.matrix_vector_elementwise_multiply(
        diffused, libsize_vst, axis=0
    )

    # Inverse transform
    if use_anscombe:
        # Inverse of y = 2*sqrt(x+3/8)  →  x = (y/2)^2 - 3/8
        X_hat = (transformed_hat / 2.0) ** 2 - 3.0 / 8.0
    else:
        # Inverse of sqrt:  x = (sqrt(x))^2
        X_hat = np.square(transformed_hat)

    # Numerical safety – negative values can appear because of
    # rounding / the Anscombe offset.
    np.maximum(X_hat, 0.0, out=X_hat)

    # ------------------------------------------------------------------
    # 8️⃣  Conditional shrinkage of tiny positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying shrinkage (beta =", beta_shrink,
                  "thresh =", shrink_thresh, ")")
        X_hat = _shrink_small_values(X_hat, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 9️⃣  Final sanity – ensure exact non‑negativity and dtype
    # ------------------------------------------------------------------
    np.maximum(X_hat, 0, out=X_hat)               # stray negatives → 0
    denoised = X_hat.astype(np.float64, copy=False)

    if verbose:
        print("[magic_denoise] finished – output shape:", denoised.shape)

    return denoised
