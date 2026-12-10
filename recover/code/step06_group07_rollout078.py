# ----------------------------------------------------------------------
#  Improved MAGIC‑2 with optimal singular‑value shrinkage
# ----------------------------------------------------------------------
import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# ----------------------------------------------------------------------
#  Helper functions (must stay top‑level)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Return column indices of the most variable genes.
    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep. ``None`` or a non‑positive value returns all.
    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.6):
    """
    Compute a weighted sum of diffusion powers
        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   @ data
    where w_i = weight_decay**i (geometric weighting, w0 = 1).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix to be diffused.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float in (0, 1]
        Geometric decay factor; larger → more weight on high‑order powers.

    Returns
    -------
    result : np.ndarray, shape (n_cells, n_features)
    """
    cur = data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _shrink_small_values_conditional(X, beta, thresh=0.8):
    """
    Compress values in the interval (0, ``thresh``) using
        x → x²/(x+β).  Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 0.8)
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

    # shrink small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger values unchanged
    out[large_mask] = X[large_mask]

    return out


def _optimal_omega(beta):
    """
    Gavish‑Donoho optimal hard‑threshold factor ω(β) for a matrix
    with aspect ratio β = min(m,n)/max(m,n) (0 < β ≤ 1).

    Reference: Gavish & Donoho, *Optimal Shrinkage of Singular Values*,
    IEEE Trans. Info. Theory 2014.
    """
    return np.sqrt(
        2.0 * (beta + 1.0)
        + (8.0 * beta) / (beta + 1.0 + np.sqrt(beta ** 2 + 14.0 * beta + 1.0))
    )


def _lowrank_shrinkage_approximation(
    X,
    max_components=None,
    random_state=None,
    verbose=False,
):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using
    optimal singular‑value shrinkage (Gavish‑Donoho).

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (rows sum to 1).
    max_components : int or None
        Upper bound on the number of singular vectors to compute.
        If ``None`` a conservative default (≈200) is used.
    random_state : int or RandomState, optional
        Seed for reproducibility.
    verbose : bool, default False
        Print a short progress message when True.

    Returns
    -------
    X_lowrank : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix after shrinkage.
    """
    n_cells, n_genes = X.shape
    if max_components is None:
        max_components = min(200, min(n_cells, n_genes) - 1)
    else:
        max_components = int(min(max_components, min(n_cells, n_genes) - 1))

    if max_components <= 0:
        return X

    if verbose:
        print("[_lowrank_shrinkage] SVD with k =", max_components)

    # Randomised SVD – fast for medium‑sized dense matrices
    svd = TruncatedSVD(
        n_components=max_components,
        algorithm="randomized",
        n_iter=7,
        random_state=random_state,
    )
    transformed = svd.fit_transform(X)          # shape (n_cells, k) = X @ V.T
    sigma = svd.singular_values_                # shape (k,)

    # -----  optimal hard‑threshold (Gavish‑Donoho)  -----
    beta = min(n_cells, n_genes) / max(n_cells, n_genes)   # ≤ 1
    omega = _optimal_omega(beta)
    tau = omega * np.median(sigma)

    # soft‑threshold (sigma → max(σ‑τ, 0)) – works well for Poisson data
    sigma_shrunk = np.maximum(sigma - tau, 0.0)
    # scaling factors σ′/σ (0 where σ ≤ τ)
    scale = np.divide(
        sigma_shrunk, sigma, out=np.zeros_like(sigma_shrunk), where=sigma != 0
    )
    # Apply scaling to the projected data (UΣ)
    transformed_shrunk = transformed * scale   # broadcasting over columns

    # Re‑project onto the gene space
    X_low = transformed_shrunk @ svd.components_

    # Clip negative entries (they have no biological meaning)
    np.maximum(X_low, 0, out=X_low)

    # Row‑normalise again (row‑stochastic)
    row_sums = X_low.sum(axis=1, keepdims=True)
    # Guard against division by zero – should not happen after clipping
    row_sums[row_sums == 0] = 1.0
    X_low /= row_sums

    return X_low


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
    beta_shrink=0.04,
    shrink_thresh=0.8,
    blend_alpha=0.9,
    cumulative=True,
    weight_decay=0.6,
    lowrank_components=None,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC
    diffusion pipeline.

    The implementation respects the *reverse‑normalisation* order that
    is mandatory for the Poisson constraint, adds optimal low‑rank
    shrinkage and keeps the fast weighted‑cumulative diffusion used in
    the original MAGIC‑2 baseline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of nearest neighbours for the graph.  If ``None`` defaults to
        ``max(10, int(0.015 * n_cells))``.
    t : int, optional
        Highest diffusion power to include.  ``None`` → ``4``.
    n_pca : int, optional
        Number of PCA dimensions for the graph.  ``None`` →
        ``min(80, n_hvg)``.
    decay : float, optional
        Gaussian kernel decay used by ``graphtools``; default ``0.4``.
    knn_max : int, optional
        Upper bound on neighbours examined during graph building.
        ``None`` → ``knn * 5``.
    random_state : int or None, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(4000, int(0.25 * n_genes))``.
    beta_shrink : float, default 0.04
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 0.8
        Upper bound for values considered “small” in the shrinkage step.
    blend_alpha : float, default 0.9
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``).  ``0 ≤ α ≤ 1``.
    cumulative : bool, default True
        Use weighted‑cumulative diffusion when ``True``; otherwise a single
        diffusion step of exactly ``t`` powers.
    weight_decay : float, default 0.6
        Geometric decay factor for weighted‑cumulative diffusion.
    lowrank_components : int or None, optional
        Upper bound on the number of singular vectors used in the
        low‑rank post‑processing step (optimal shrinkage).  ``None`` → ``n_pca``.
    verbose : bool, default False
        If set, prints progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & default hyper‑parameters
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # sensible defaults (tuned for the PBMC set)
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
    if lowrank_components is None:
        lowrank_components = n_pca

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t,
              "n_pca:", n_pca,
              "decay:", decay,
              "n_hvg:", n_hvg,
              "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh,
              "blend_alpha:", blend_alpha,
              "weight_decay:", weight_decay,
              "cumulative:", cumulative,
              "lowrank_components:", lowrank_components)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Freeman–Tukey like)
    # ------------------------------------------------------------------
    offset = 0.5          # stabilises sqrt near zero
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *inside* the √‑space
    # ------------------------------------------------------------------
    # Row‑stochastic (rows sum to ≈1)
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (used only for graph construction)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size, "genes used")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix (P)

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion of the *full* normalised data
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            data = _weighted_cumulative_diffuse(
                X_norm, diff_op, t, weight_decay=weight_decay
            )
        else:
            data = X_norm.copy()
            for _ in range(t):
                data = diff_op.dot(data)
    else:
        data = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Optimal low‑rank reconstruction (Gavish‑Donoho shrinkage)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank shrinkage (max components = {})".format(
                lowrank_components))
        data = _lowrank_shrinkage_approximation(
            data,
            max_components=lowrank_components,
            random_state=rnd,
            verbose=verbose,
        )

    # ------------------------------------------------------------------
    # 7️⃣  Blending – avoid over‑smoothing
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending with raw (α = {})".format(blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform & restore original library scale
    # ------------------------------------------------------------------
    # (√‑space)² → count‑scale (offset stays as in the original MAGIC pipeline)
    data = np.square(data)                                 # (√)²
    data = data * libsize_sqrt[:, None]                    # restore per‑cell library size

    # ------------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small entries (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage (β={}, thresh={})".format(
                beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 🔟  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
