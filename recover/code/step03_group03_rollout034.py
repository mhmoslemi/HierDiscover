# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
#  (robust per‑gene scaling, adaptive knn, stronger tiny‑value squeeze)
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import sklearn.metrics
from typing import Tuple, Optional


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving larger ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied.
    Zero entries stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _diffuse_data(data, diff_op, n_iter: int):
    """
    Apply the diffusion operator `diff_op` repeatedly `n_iter` times.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (shape cells × cells).
    n_iter : int
        Number of diffusion steps (power of the operator).

    Returns
    -------
    np.ndarray
        Diffused matrix, dense.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _scale_features(
    X: np.ndarray,
    robust: bool = True,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Scale each gene (column) to unit variance.

    If ``robust`` is True, scaling is based on the Median‑Absolute‑Deviation
    (MAD) which is far less sensitive to outliers than the ordinary
    standard deviation.

    Zero‑variance columns are left unchanged (scale = 1).

    Returns
    -------
    X_scaled : np.ndarray
        Scaled data.
    scale : np.ndarray
        1‑D array of scaling factors (length = n_genes).
    """
    if robust:
        # robust estimate of dispersion: MAD (≈0.6745 σ for a normal)
        median = np.median(X, axis=0)
        mad = np.median(np.abs(X - median), axis=0)
        scale = mad * 1.4826  # convert MAD to an approximate σ
        # fall back to std for genes with MAD≈0
        std = np.std(X, axis=0)
        low = scale < eps
        if np.any(low):
            scale[low] = std[low]
        # final safety‑net – any remaining zero scale becomes 1
        scale[scale < eps] = 1.0
    else:
        # plain standard‑deviation scaling
        scale = np.std(X, axis=0)
        scale[scale < eps] = 1.0

    X_scaled = X / scale
    return X_scaled, scale


def magic_denoise(
    X,
    knn: Optional[int] = None,
    t: int = 3,
    n_pca: Optional[int] = None,
    solver: str = "approximate",
    decay: float = 0.75,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.05,
    alpha: float = 0.35,
    scale_features: bool = True,
    robust_scaling: bool = True,
    min_zero_threshold: float = 1e-2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion with
    *reversed* normalisation, robust per‑gene scaling and a stronger tiny‑value
    squeeze.

    The workflow (tuned for the PBMC benchmark) is:

    1️⃣  Square‑root variance‑stabilising transform (no library‑size normalisation).
    2️⃣  Optional robust per‑gene scaling to unit variance.
    3️⃣  Build a k‑NN graph on the scaled √‑values.
    4️⃣  Diffuse the scaled √‑values (exact or Nystrom‑approximate).
    5️⃣  Undo the gene‑wise scaling.
    6️⃣  Linear blend of raw √‑values and the diffused √‑values (parameter ``alpha``).
    7️⃣  Library‑size normalise the blend (rows → sum = 1) while keeping the √‑library size.
    8️⃣  Inverse √‑transform + restore the original library size.
    9️⃣  Aggressive shrinkage of very small positive values (helps the Poisson loss).
    🔟  Hard‑threshold tiny entries to exact zero.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn : int, optional
        Number of nearest neighbours.  If *None* an adaptive value
        ``max(5, min(20, int(np.sqrt(n_cells) / 2)))`` is used.
    t : int, default 3
        Number of diffusion steps (power of the diffusion operator).
    n_pca : int, optional
        Dimensionality of the PCA space used for graph construction.
        If *None* the value ``min(50, n_genes)`` is used.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the Nystrom‑approximate diffusion operator
        (fast for large data) or the exact one.
    decay : float, default 0.75
        Distance‑decay parameter for the Gaussian kernel.
    knn_max : int, optional
        Upper bound on the number of neighbours examined during graph
        construction (defaults to ``3 × knn``).
    random_state : int, RandomState or None, default None
        Random seed for reproducibility of the graph.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    beta_shrink : float, default 0.05
        Strength of the post‑processing shrinkage (see :func:`_shrink_small_values`).
    alpha : float, default 0.35
        Linear mixing weight for the diffused signal (0 → no diffusion,
        1 → fully diffused).  A moderate value keeps many true zeros,
        improving the Poisson loss while still benefiting from smoothing.
    scale_features : bool, default True
        If True, each gene is scaled to unit variance in √‑space before
        graph construction.
    robust_scaling : bool, default True
        If ``scale_features`` is True, use robust scaling (MAD) instead of
        plain standard‑deviation scaling.
    min_zero_threshold : float, default 1e‑2
        After shrinkage, any entry < this value is set to exact zero.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for compatibility with earlier versions.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣ Convert to dense float array (no copy if already float)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣ Square‑root VST (no library‑size normalisation yet)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 2️⃣ Optional per‑gene scaling (unit variance, robust optional)
    # --------------------------------------------------------------
    if scale_features:
        X_scaled, gene_scale = _scale_features(
            X_sqrt, robust=robust_scaling, eps=1e-12
        )
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣ Determine parameters for graph building
    # --------------------------------------------------------------
    if knn is None:
        # Adaptive neighbour count – clamped to a sensible range.
        knn = max(5, min(20, int(np.sqrt(n_cells) / 2)))
    if knn_max is None:
        knn_max = knn * 3
    if n_pca is None:
        n_pca = min(50, n_genes)

    # --------------------------------------------------------------
    # 4️⃣ Build the k‑NN graph on the (scaled) √‑values
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Building graph (knn=%d, n_pca=%d) …" % (knn, n_pca))
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 5️⃣ Choose the matrix that will be diffused (exact vs Nystrom)
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 6️⃣ Diffuse ``t`` steps
    # --------------------------------------------------------------
    if t < 1:
        raise ValueError("Diffusion time `t` must be >= 1")
    if verbose:
        print("[magic_denoise] Diffusing for t =", t, "steps …")
    data = _diffuse_data(data, diff_op, t)

    # --------------------------------------------------------------
    # 7️⃣ Project back to gene space (inverse Nystrom if needed)
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 8️⃣ Undo gene‑wise scaling to obtain diffused √‑values
    # --------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale  # broadcast over columns

    # --------------------------------------------------------------
    # 9️⃣ Linear blend of raw and diffused √‑values
    # --------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # --------------------------------------------------------------
    # 🔟 Library‑size normalisation (rows → sum = 1) – keep sqrt‑library size
    # --------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )
    # ``libsize_sqrt`` is 1‑D (length = n_cells)

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Inverse √‑transform + restore original library size
    # --------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]

    # Clip any negative artefacts that can appear due to floating‑point noise
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Aggressive shrinkage of tiny positive values (helps Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (beta = {:.3g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Hard‑threshold remaining near‑zeros to exact 0
    # --------------------------------------------------------------
    if min_zero_threshold > 0.0:
        if verbose:
            print("[magic_denoise] Zero‑thresholding values < {:.2e}".format(min_zero_threshold))
        denoised[denoised < min_zero_threshold] = 0.0

    # --------------------------------------------------------------
    # 1️⃣4️⃣ Return dense array with the same shape as the input.
    # --------------------------------------------------------------
    return denoised
