# ----------------------------------------------------------------------
#  Improved MAGIC‑2 style denoising with extra gene‑wise rescaling &
#  aggressive low‑rank + zero‑thresholding
# ----------------------------------------------------------------------
import numpy as np
import scprep
import scprep.utils
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD


# ----------------------------------------------------------------------
#  Helper functions (all top‑level)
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

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.5):
    """
    Weighted average of diffusion powers:

        (w0 * I + w1 * P + … + w_n * Pⁿ) / Σ w_i   @ data

    where w_i = weight_decay**i (geometric weighting, w0 = 1).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Data to be diffused (row‑stochastic already normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float in (0, 1]
        Geometric decay factor; larger values → more weight on high‑order
        powers, smaller → stronger emphasis on the raw data.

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
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping x → x²/(x+β) is applied.
    Zeros stay zero.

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


def _lowrank_approximation(X, n_components, random_state=None):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using randomized SVD.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (rows sum to 1).
    n_components : int
        Number of singular vectors to retain.  Must be > 0.
    random_state : int or RandomState, optional
        Seed for reproducibility.

    Returns
    -------
    X_lowrank : np.ndarray, shape (n_cells, n_genes)
        Re‑constructed matrix with negative entries set to 0 and rows again
        normalised to sum to 1.
    """
    if n_components is None or n_components <= 0:
        return X

    n_cells, n_genes = X.shape
    n_components = int(min(n_components, n_cells - 1, n_genes - 1))
    if n_components <= 0:
        return X

    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        n_iter=5,
        random_state=random_state,
    )
    transformed = svd.fit_transform(X)
    X_recon = svd.inverse_transform(transformed)

    # Clip negative values – they cannot be interpreted as expression
    np.maximum(X_recon, 0, out=X_recon)

    # Row‑normalise again (row‑stochastic)
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _gene_mean_rescale(X, target_means, eps=1e-12):
    """
    Rescale each gene (column) so that its average matches ``target_means``.
    After rescaling the rows are re‑normalised to keep the matrix stochastic.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (rows sum to 1).
    target_means : np.ndarray, shape (n_genes,)
        Desired column‑wise means (e.g. those of the original normalised data).
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    X_rescaled : np.ndarray, same shape as ``X``.
    """
    cur_means = X.mean(axis=0)
    scale = target_means / (cur_means + eps)
    X_rescaled = X * scale

    # Re‑normalise rows
    row_sums = X_rescaled.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_rescaled /= row_sums
    return X_rescaled


def _apply_zero_threshold(X, thresh):
    """
    Set all entries strictly smaller than ``thresh`` to zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    thresh : float
        Values < thresh become exactly zero.

    Returns
    -------
    X with small entries zeroed (in‑place modification of the view).
    """
    if thresh is None or thresh <= 0:
        return X
    X = np.asarray(X, copy=False)
    X[X < thresh] = 0.0
    return X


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
    blend_alpha=0.8,
    cumulative=True,
    weight_decay=0.5,
    lowrank_components=None,
    zero_thresh=0.05,
    gene_rescale=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The routine follows the *reverse‑normalisation* order (variance‑stabilise,
    normalise, diffuse, low‑rank, gene‑wise rescaling, inverse‑transform) which
    is required for the Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs : graph‑building
        hyper‑parameters (defaults tuned for PBMC).

    n_hvg : int or None (default: min(4000, 0.25 × n_genes))
        Number of highly‑variable genes used for graph construction.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional small‑value shrinkage step.

    blend_alpha : float in [0, 1] (default 0.8)
        Weight of the diffused matrix when blended with the raw normalised
        matrix (α·diffused + (1‑α)·raw).

    cumulative : bool (default True)
        Use weighted‑cumulative diffusion (otherwise a single‑step diffusion of
        exactly ``t`` powers).

    weight_decay : float in (0, 1] (default 0.5)
        Geometric decay for the weighted‑cumulative diffusion.

    lowrank_components : int or None (default 30 or ``n_pca`` if smaller)
        Number of singular vectors kept in the low‑rank post‑processing step.

    zero_thresh : float (default 0.05)
        Values below this threshold are forced to exactly zero (helps Poisson
        loss).

    gene_rescale : bool (default True)
        After diffusion, rescale each gene to preserve its original mean.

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
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # Hyper‑parameter defaults tuned for typical PBMC data
    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 3                 # a bit less diffusion than the baseline
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)
    if lowrank_components is None:
        lowrank_components = min(30, n_pca)   # aggressive low‑rank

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
              "lowrank_components:", lowrank_components,
              "zero_thresh:", zero_thresh,
              "gene_rescale:", gene_rescale)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform
    # ------------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in the √‑space (row‑stochastic)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )  # rows now sum to 1

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection for graph construction only
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size,
              "genes used for graph")
    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (graphtools)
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
    # 5️⃣  Diffuse the full normalised data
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
    # 6️⃣  Low‑rank reconstruction (optional – highly beneficial)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank projection (k = {})".format(
                lowrank_components))
        data = _lowrank_approximation(data, lowrank_components,
                                      random_state=rnd)

    # ------------------------------------------------------------------
    # 7️⃣  Blend with the raw normalised matrix (avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(
                blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑wise mean rescaling (preserves overall gene
    #     expression levels → better MSE after log‑normalisation)
    # ------------------------------------------------------------------
    if gene_rescale:
        if verbose:
            print("[magic_denoise] gene‑wise mean rescaling")
        target_means = X_norm.mean(axis=0)
        data = _gene_mean_rescale(data, target_means)

    # ------------------------------------------------------------------
    # 9️⃣  Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                               # (√‑space)² → count‑scale
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0
    )                                                     # restore per‑cell library size

    # ------------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(
            data, beta_shrink, shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Hard zero‑threshold (push sub‑detectable values to exact zero)
    # ------------------------------------------------------------------
    if zero_thresh and zero_thresh > 0:
        if verbose:
            print("[magic_denoise] applying zero threshold =", zero_thresh)
        data = _apply_zero_threshold(data, zero_thresh)

    # ------------------------------------------------------------------
    # 🔒  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
