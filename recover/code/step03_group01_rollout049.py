# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser for scRNA‑seq count matrices
# ----------------------------------------------------------------------
# Author:  OpenAI (ChatGPT)
# Version: 2024‑06‑10
# ----------------------------------------------------------------------

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.decomposition import TruncatedSVD
from typing import Iterable, Sequence, Optional, Union

# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------


def _select_hvg(X_norm: np.ndarray, n_hvg: Optional[int]) -> np.ndarray:
    """
    Return column indices of the ``n_hvg`` most‑variable genes computed on the
    library‑size‑normalised √‑space.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑transformed data.
    n_hvg : int or None
        Desired number of HVGs.  If ``None`` or ``0`` all genes are kept.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])
    variances = np.var(X_norm, axis=0)
    # `np.argpartition` is O(n) and returns unordered top‑k indices
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _shrink_small_values_conditional(
    X: np.ndarray, beta: float, thresh: float = 1.0
) -> np.ndarray:
    """
    Shrink only very small positive entries while leaving larger entries
    untouched.  For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied;
    zeros stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength; larger values compress the smallest numbers more.
    thresh : float, optional (default = 1.0)
        Upper bound that defines “small’’ values.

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
    # shrink small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    # keep large values unchanged
    out[large_mask] = X[large_mask]
    return out


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply a diffusion operator ``n_iter`` times to a dense matrix.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Diffused matrix (same shape as ``data``).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _diffuse_multi(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    t_vals: Sequence[int],
    weights: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """
    Multiscale diffusion – a weighted average of ``diff_op`` applied a
    collection of powers ``t_vals`` to ``data``.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Input matrix in √‑normalised space.
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    t_vals : sequence of int
        Diffusion powers to evaluate (e.g. ``[1, 2, 3]``).  ``0`` is allowed and
        corresponds to the original matrix.
    weights : sequence of float, optional
        Relative importance of each power.  If ``None`` all powers are weighted
        equally.

    Returns
    -------
    np.ndarray
        Weighted‑average diffusion result (same shape as ``data``).
    """
    t_array = np.asarray(t_vals, dtype=int)
    if t_array.ndim != 1 or np.any(t_array < 0):
        raise ValueError("t_vals must be a 1‑D array of non‑negative integers")
    max_t = int(t_array.max())
    # Pre‑compute successive diffusions up to max_t
    diffs = [data]  # diff for t = 0
    cur = data
    for _ in range(1, max_t + 1):
        cur = diff_op.dot(cur)
        diffs.append(cur)

    if weights is None:
        w = np.ones_like(t_array, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != t_array.shape:
            raise ValueError("weights must have same length as t_vals")
    if np.allclose(w, 0):
        raise ValueError("All diffusion weights are zero")

    # Weighted sum
    out = np.zeros_like(data, dtype=np.float64)
    for ti, wi in zip(t_array, w):
        out += wi * diffs[ti]
    out /= w.sum()
    return out


def _lowrank_approx(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Low‑rank reconstruction of a dense matrix using Truncated‑SVD.  The output
    is forced to be non‑negative.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Input matrix (already √‑normalised and library‑size‑scaled).
    n_components : int
        Number of singular vectors to retain.
    random_state : int or None
        Random seed for the SVD solver.

    Returns
    -------
    np.ndarray
        Approximation of ``X`` with rank ``n_components`` (non‑negative).
    """
    if n_components <= 0 or n_components >= min(X.shape):
        return X.copy()
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    # Fit on the full matrix – it is dense at this point
    transformed = svd.fit_transform(X)
    reconstructed = svd.inverse_transform(transformed)
    # Clip negative entries (they are artefacts of the linear reconstruction)
    np.maximum(reconstructed, 0.0, out=reconstructed)
    return reconstructed


# ----------------------------------------------------------------------
# Main denoiser
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 10,
    t: Union[int, Sequence[int]] = (1, 2),
    t_weights: Optional[Sequence[float]] = None,
    n_pca: int = 30,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    n_hvg: Optional[int] = 3000,
    beta_shrink: float = 0.07,
    shrink_thresh: float = 1.0,
    alpha: float = 0.5,
    scale_genes: bool = True,
    lr_weight: float = 0.2,
    lr_n_components: Optional[int] = None,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion.  The method respects the “reversed normalisation” order that
    preserves Poisson‑likelihood properties and adds two optional refinements:

    1. **Multiscale diffusion** – a weighted sum of several diffusion powers.
    2. **Low‑rank (PCA) refinement** – a cheap Truncated‑SVD reconstruction that
       captures the dominant signal and is blended with the diffused matrix.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, default 10
        Number of nearest neighbours for the graph.
    t : int or sequence of int, default (1, 2)
        Diffusion powers.  If a scalar is given standard (single‑step)
        diffusion is performed with that many iterations; if a sequence,
        multiscale diffusion is applied.
    t_weights : sequence of float, optional
        Relative weight of each diffusion power in ``t``.  If omitted all
        powers are weighted equally.
    n_pca : int, default 30
        Number of PCA dimensions used internally by ``graphtools.Graph``.
    decay : float, default 1.0
        Decay factor for the Gaussian kernel in graph construction.
    knn_max : int or None, default ``knn*3``
        Upper bound on the neighbours examined during graph building.
    random_state : int or None, optional
        Random seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores for neighbour search.
    n_hvg : int or None, default 3000
        Number of highly‑variable genes for graph construction.
    beta_shrink : float, default 0.07
        Strength of the conditional shrinkage applied to very small values.
    shrink_thresh : float, default 1.0
        Upper bound that defines “small’’ values for shrinkage.
    alpha : float, default 0.5
        Weight of the diffused (or low‑rank‑augmented) matrix when blending
        with the original √‑normalised data.
    scale_genes : bool, default True
        If True, Z‑score the HVG matrix before building the neighbourhood graph.
    lr_weight : float, default 0.2
        Weight of the low‑rank reconstruction when mixing with the diffused
        matrix (0 disables the low‑rank step).
    lr_n_components : int or None, optional
        Number of SVD components for the low‑rank step.  If ``None`` the value
        of ``n_pca`` is used (but never exceeding the number of genes − 1).
    verbose : bool, default False
        If True, prints progress messages.
    **kwargs
        Additional keyword arguments are ignored (kept for backward
        compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Raw → √‑transform → library‑size normalisation (in √‑space)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # raw counts
    if verbose:
        print("[magic_denoise] raw matrix shape =", X_arr.shape)

    # Variance‑stabilising square‑root (Poisson)
    X_sqrt = np.sqrt(X_arr)

    # Row‑wise library‑size normalisation *in √‑space* (sum per cell = 1)
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    if verbose:
        print(
            "[magic_denoise] after √ + lib‑size normalisation – "
            "mean per‑cell sum ≈",
            np.mean(np.sum(X_norm, axis=1)),
        )

    # ------------------------------------------------------------------
    # 2️⃣  Highly‑variable gene selection (for graph construction only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "highly‑variable genes")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 3️⃣  Optional gene‑wise Z‑scoring (helps distance calculations)
    # ------------------------------------------------------------------
    if scale_genes:
        gene_means = np.mean(X_graph, axis=0)
        gene_std = np.std(X_graph, axis=0)
        gene_std[gene_std == 0] = 1.0
        X_graph = (X_graph - gene_means) / gene_std

    # ------------------------------------------------------------------
    # 4️⃣  Build k‑NN graph (approximate Nystrom by default)
    # ------------------------------------------------------------------
    n_cells = X_arr.shape[0]
    if knn >= n_cells:
        knn = max(1, n_cells - 1)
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion (single‑scale or multiscale)
    # ------------------------------------------------------------------
    if isinstance(t, (list, tuple, np.ndarray)):
        # multiscale diffusion
        t_vals = list(t)
        diffused = _diffuse_multi(X_norm, diff_op, t_vals, t_weights)
        if verbose:
            print(
                f"[magic_denoise] multiscale diffusion with powers {t_vals}"
                f" and weights {t_weights if t_weights is not None else 'equal'}"
            )
    else:
        # standard single‑scale diffusion
        n_iter = int(t)
        diffused = _diffuse_data(X_norm, diff_op, n_iter)
        if verbose:
            print(f"[magic_denoise] diffusion with t = {n_iter}")

    # ------------------------------------------------------------------
    # 6️⃣  Optional low‑rank (PCA) refinement before blending
    # ------------------------------------------------------------------
    if lr_weight > 0.0:
        # number of components: respect user request but never exceed matrix size
        max_comp = min(X_norm.shape[1] - 1, X_norm.shape[0] - 1)
        n_comp = lr_n_components if lr_n_components is not None else n_pca
        n_comp = int(min(max_comp, max(1, n_comp)))
        if verbose:
            print(f"[magic_denoise] low‑rank reconstruction with {n_comp} components")
        X_lowrank = _lowrank_approx(X_norm, n_components=n_comp, random_state=random_state)
        # blend diffused and low‑rank reconstructions
        diffused = (1.0 - lr_weight) * diffused + lr_weight * X_lowrank

    # ------------------------------------------------------------------
    # 7️⃣  Blend (α) the original normalised matrix with the (optionally
    #     low‑rank‑augmented) diffused matrix.
    # ------------------------------------------------------------------
    alpha = np.clip(alpha, 0.0, 1.0)
    blended = (1.0 - alpha) * X_norm + alpha * diffused

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    # square (√‑space) → counts (up to a constant)
    denoised = np.square(blended)
    # bring back the per‑cell library size that was removed in step 1
    denoised *= libsize_sqrt[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Shrink very small positive values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(
                f"[magic_denoise] applying conditional shrinkage (β={beta_shrink}, "
                f"thresh={shrink_thresh})"
            )
        denoised = _shrink_small_values_conditional(denoised, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 🔟  Safety – clip negatives / numerical epsilons
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    eps = np.finfo(denoised.dtype).eps
    denoised[denoised < eps] = 0.0

    if verbose:
        print("[magic_denoise] denoising complete – returned matrix shape:", denoised.shape)

    return denoised
