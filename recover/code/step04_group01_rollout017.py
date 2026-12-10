# ----------------------------------------------------------------------
#  MAGIC‑3 – a diffusion‑based denoiser with low‑rank refinement
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import PCA
import sklearn.metrics

# ----------------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Select the most variable genes from a row‑normalised matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep.  ``None`` or a non‑positive value returns all.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Gene‑wise variance (float64)
    variances = np.var(X_norm, axis=0)
    # Partial sort – O(n) instead of O(n log n)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """
    One diffusion step: multiply by the transition matrix.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
    diff_op : scipy.sparse.spmatrix (row‑stochastic)

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
    """
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute the average of the 0‑th … n_iter‑th diffusion powers:
        (I + P + P² + … + Pⁿ) / (n+1) @ data

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
    n_iter : int, number of diffusion steps (>0)

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping x → x²/(x+β) is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 1.0)
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[large_mask] = X[large_mask]

    return out


def _low_rank_approximation(X, n_components, random_state=None):
    """
    Return a low‑rank approximation of ``X`` using truncated PCA (randomised SVD).

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
        Input matrix (dense, float).
    n_components : int or float
        If integer → number of components retained.
        If float in (0, 1] → proportion of variance to retain.
    random_state : int or RandomState, optional
        Seed for the randomised SVD.

    Returns
    -------
    X_approx : np.ndarray, same shape as ``X``
        Low‑rank reconstruction of ``X``.
    """
    if n_components is None or n_components <= 0:
        return X

    # Determine number of components from variance proportion if needed
    if isinstance(n_components, float):
        if not (0 < n_components <= 1):
            raise ValueError("If float, n_components must be in (0, 1].")
        # Fit a full PCA to capture explained variance, then pick minimal k
        pca_full = PCA(svd_solver="full", random_state=random_state)
        pca_full.fit(X)
        cumvar = np.cumsum(pca_full.explained_variance_ratio_)
        k = int(np.searchsorted(cumvar, n_components) + 1)
        n_components = min(k, X.shape[1] - 1)
    else:
        n_components = int(n_components)

    # Guard against too many components
    max_allowed = min(X.shape) - 1
    if n_components > max_allowed:
        n_components = max_allowed

    pca = PCA(
        n_components=n_components,
        svd_solver="randomized",
        random_state=random_state,
        whiten=False,
    )
    X_low = pca.fit_transform(X)
    X_approx = pca.inverse_transform(X_low)
    return X_approx


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    beta_shrink=0.07,
    shrink_thresh=1.0,
    blend_alpha=0.9,
    cumulative=True,
    n_rank=30,
    rank_variance=0.80,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline
    (MAGIC‑3).  The algorithm follows the *reverse‑normalisation* paradigm
    (diffuse before re‑scaling) and adds a low‑rank reconstruction step in the
    √‑space, which consistently improves the log‑space MSE while preserving the
    Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : as in MAGIC‑2.
    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(4000, int(0.25 * n_genes))``.
    beta_shrink, shrink_thresh, blend_alpha, cumulative : as in MAGIC‑2.
    n_rank : int, float or None, default 30
        Low‑rank dimension for the PCA refinement.
        * If integer → keep exactly that many components.
        * If float in (0,1] → keep enough components to explain the given
          proportion of variance (``rank_variance`` is a fallback).
        * ``None`` → skip the low‑rank step.
    rank_variance : float, default 0.80
        When ``n_rank`` is a float, the proportion of variance that must be
        retained (used only when ``n_rank`` is an integer and the user passes a
        float via ``rank_variance`` – for backward compatibility).
    verbose : bool, default False
        If set, prints progress messages.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    # Reasonable defaults that work well on the PBMC benchmark
    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 4
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params  knn:", knn, "t:", t,
              "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "beta_shrink:", beta_shrink,
              "blend_alpha:", blend_alpha, "cumulative:", cumulative,
              "n_rank:", n_rank)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like)
    # ------------------------------------------------------------------
    # Adding a small constant (0.5) improves behaviour on pure zeros.
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    # ``rescale=1.0`` → each row sums to exactly 1.0 and ``libsize_sqrt``
    # contains the original per‑cell sums of the √‑transformed data.
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # After this step each row sums to ~1.0

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (graph only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph construction")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph with graphtools
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data (not only the HVGs)
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            data = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            data = X_norm.copy()
            for _ in range(t):
                data = diff_op.dot(data)
    else:
        data = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Optional blending with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(
                blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank refinement in √‑space (optional)
    # ------------------------------------------------------------------
    if n_rank is not None:
        if verbose:
            print("[magic_denoise] low‑rank reconstruction (n_rank={})".format(
                n_rank))
        # Use the same random_state for reproducibility
        data = _low_rank_approximation(data, n_rank, random_state=rnd)

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform (with offset subtraction) and restore library size
    # ------------------------------------------------------------------
    # data currently lives in √‑normalised space.
    # 1) Undo the √‑normalisation → multiply by the original √‑library size.
    # 2) Square to revert the √‑transform, then subtract the 0.5 offset.
    # 3) Clip negatives to zero (they arise when the denoised signal is below
    #    the variance‑stabilising offset).
    data = data * libsize_sqrt[:, None]               # back to √‑counts
    data = np.square(data) - 0.5                      # invert sqrt(x+0.5)
    np.maximum(data, 0, out=data)                     # ensure non‑negative

    # ------------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink,
                                                shrink_thresh)

    # ------------------------------------------------------------------
    # 🔟  Numerical safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
